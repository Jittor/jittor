"""Compile the real scratch owner against fake ACL/allocator services.

These checks prove host lifecycle contracts only. Actual CANN memory release,
physical placement and arithmetic remain separate real-device qualification.
Can run directly without pytest's framework-loading conftest.
"""
from pathlib import Path
import ast
import sysconfig
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]


class TestAclWorkspaceLifecycle(unittest.TestCase):
    def test_actual_binding_generator_without_framework_imports(self):
        compiler_file = ROOT / 'python/jittor/build/pyjt_compiler.py'
        tree = ast.parse(compiler_file.read_text())
        removed = [node for node in tree.body if isinstance(node, ast.ImportFrom)
                   and (node.module or '').startswith('jittor_utils')]
        self.assertEqual(len(removed), 2)
        tree.body = [node for node in tree.body if node not in removed]

        class SourceOnlyLog:
            def __getattr__(self, name):
                if name in ('f', 'fatal'):
                    def fail(*args):
                        raise RuntimeError(str(args))
                    return fail
                return lambda *args: None

        namespace = {'__name__': '_source_only_pyjt_generator',
                     'LOG': SourceOnlyLog(),
                     'core_root': lambda unused: str(ROOT / 'src')}
        exec(compile(tree, str(compiler_file), 'exec'), namespace)
        info_header = ROOT / 'src/mem/acl_workspace_info.h'
        memory_header = ROOT / 'src/mem/mem_info.h'
        # Two annotated classes in one header reproduce the original build
        # failure; the binding generator intentionally accepts one per header.
        with self.assertRaises(AssertionError):
            namespace['compile_src'](memory_header.read_text() + info_header.read_text(),
                                     'combined-invalid-header.h', 'invalid')
        info = namespace['compile_src'](info_header.read_text(), str(info_header), 'acl_workspace_info')
        memory = namespace['compile_src'](memory_header.read_text(), str(memory_header), 'mem_info')
        self.assertIn('AclWorkspaceInfo', info)
        self.assertIn('allocator_name', info)
        self.assertIn('acl_release_workspace', info)
        self.assertIn('acl_workspace_info', info)
        self.assertIn('MemInfo', memory)
        with tempfile.TemporaryDirectory(prefix='acl-workspace-pyjt-') as temporary:
            (Path(temporary) / 'gen').mkdir()
            namespace['compile'](temporary, str(ROOT / 'python/jittor'))
            generated = sorted((Path(temporary) / 'gen').glob('pyjt_*.cc'))
            self.assertTrue(any(p.name == 'pyjt_acl_workspace_info.cc' for p in generated))
            self.assertTrue(any(p.name == 'pyjt_mem_info.cc' for p in generated))
            compiler = shutil.which('g++')
            self.assertIsNotNone(compiler)
            for name in ('pyjt_acl_workspace_info.cc', 'pyjt_mem_info.cc'):
                parsed = subprocess.run([compiler, '-std=c++14', '-fPIC', '-fsyntax-only',
                                         '-I' + str(ROOT / 'src'),
                                         '-I' + sysconfig.get_path('include'),
                                         str(Path(temporary) / 'gen' / name)],
                                        capture_output=True, text=True)
                self.assertEqual(parsed.returncode, 0, parsed.stderr)

    def test_real_owner_and_public_boundary_with_fake_services(self):
        compiler = shutil.which('g++')
        self.assertIsNotNone(compiler, 'A C++ compiler is required for the host lifecycle test')
        header = (ROOT / 'src/mem/acl_workspace_info.h').read_text()
        start = header.index('struct AclWorkspaceInfo {')
        struct = header[start:header.index('\n};', start) + 3]
        api = (ROOT / 'src/mem/mem_info.cc').read_text()
        start = api.index('AclWorkspaceInfo acl_workspace_info(int device) {')
        api = api[start:api.index('\nMemInfo mem_info(false);', start)]
        with tempfile.TemporaryDirectory(prefix='acl-workspace-host-') as temporary:
            base = Path(temporary)

            def put(name, value):
                path = base / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value)

            put('runtime/public_streams.h', '\n#pragma once\n#include <memory>\nnamespace jittor {\nenum class BackendId { Acl };\nstruct Device { BackendId backend; int index; };\nstruct BackendStream { Device device; void* handle; };\ninline std::weak_ptr<void>& observed_workspace_stream_lease() {\n    static std::weak_ptr<void> value; return value;\n}\ninline std::shared_ptr<void> public_stream_resource_lease(BackendStream stream) {\n    // Explicit host resource-owner service, not a native stream or query.\n    // The actual workspace must retain/release this genuine shared owner.\n    auto owner = std::make_shared<int>(stream.device.index);\n    observed_workspace_stream_lease() = owner;\n    return owner;\n}\n}\n')
            put('core/common.h', r'''
#pragma once
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#define EXTERN_LIB
namespace jittor {
using int64 = long long;
using uint64 = unsigned long long;
using string = std::string;
struct Check {
    bool failed;
    std::ostringstream text;
    explicit Check(bool failed) : failed(failed) {}
    template<class T> Check& operator<<(const T& value) { if (failed) text << value; return *this; }
    ~Check() noexcept(false) { if (failed) throw std::runtime_error(text.str()); }
};
}
#define ASSERT(value) ::jittor::Check(!(value))
#define USER_CHECK(value) ::jittor::Check(!(value))
// Model the weakest logging policy: only the new checked branch can throw.
#define LOGf ::jittor::Check(false)
''')
            put('mem/mem_info.h', '#pragma once\n#include "core/common.h"\nnamespace jittor {\n' + struct + '\n}\n')
            put('mem/allocator.h', r'''
#pragma once
#include "core/common.h"
namespace jittor {
struct Allocator {
    int selected_device = 0;
    bool accelerator = true;
    const char* label;
    int allocs = 0, frees = 0, gcs = 0;
    size_t next = 1;
    struct Item { size_t bytes; size_t allocation; };
    std::map<void*, Item> held;
    explicit Allocator(const char* label) : label(label) {}
    void* alloc(size_t bytes, size_t& allocation) {
        void* address = std::malloc(bytes); assert(address);
        allocation = next++; held[address] = {bytes, allocation}; ++allocs; return address;
    }
    void free(void* address, size_t bytes, size_t allocation) {
        auto found = held.find(address); assert(found != held.end());
        assert(found->second.bytes == bytes && found->second.allocation == allocation);
        held.erase(found); ++frees; std::free(address);
    }
    void gc() { ++gcs; }
    int device() const { return selected_device; }
    bool is_cuda() const { return accelerator; }
    const char* name() const { return label; }
};
Allocator* get_allocator(int device, bool accelerator);
}
''')
            put('core/executor.h', r'''
#pragma once
#include "mem/allocator.h"
namespace jittor {
struct Executor { Allocator* temp_allocator = nullptr; };
Executor& runtime_executor();
}
''')
            put('acl_runtime.h', r'''
#pragma once
#include "core/common.h"
namespace jittor {
using aclrtStream = void*;
using aclError = int;
constexpr int ACL_SUCCESS = 0;
extern int selected, graphs, queries, waits, lock_depth, drains;
extern bool failed_wait, pending;
int acl_runtime_current_device();
aclrtStream acl_current_stream();
int acl_live_graphs();
aclError aclrtSynchronizeStream(aclrtStream stream);
aclError aclrtGetDevice(int32_t* device);
aclError aclrtSetDevice(int32_t device);
void sync_all(bool device_sync);
struct ExecutorEntryScope {
    ExecutorEntryScope() { ++lock_depth; }
    ~ExecutorEntryScope() { --lock_depth; }
};
}
''')
            put('acl_workspace.h', (ROOT / 'backends/acl/include/acl_workspace.h').read_text())
            owner = str(ROOT / 'backends/acl/src/workspace.cc').replace('\\', '/')
            harness = '#include "' + owner + '"\nnamespace jittor {\n' + api + r'''
int selected = 0, graphs = 0, queries = 0, waits = 0, lock_depth = 0, drains = 0;
bool failed_wait = false, pending = false;
Allocator first("first-original-owner"), second("second-original-owner");
Executor executor;
Executor& runtime_executor() { return executor; }
Allocator* get_allocator(int device, bool accelerator) { assert(device == 0 && accelerator); return &first; }
int acl_runtime_current_device() { ++queries; return selected; }
aclrtStream acl_current_stream() { return reinterpret_cast<void*>(0x123); }
int acl_live_graphs() { return graphs; }
aclError aclrtSynchronizeStream(aclrtStream stream) { assert(stream == reinterpret_cast<void*>(0x123)); ++waits; return failed_wait ? 7 : ACL_SUCCESS; }
aclError aclrtGetDevice(int32_t* device) { *device = selected; return ACL_SUCCESS; }
aclError aclrtSetDevice(int32_t device) { selected = device; return ACL_SUCCESS; }
void sync_all(bool device_sync) {
    assert(device_sync && lock_depth == 0); ++drains;
    if (pending) { mallocWorkSpace(400); pending = false; }
}
template<class F> bool rejects(F callback) {
    try { callback(); } catch (const std::runtime_error&) { return true; }
    return false;
}
int run() {
    executor.temp_allocator = &first;
    // A pure query neither constructs owner state nor queries/initializes ACL.
    assert(workspace_state() == nullptr);
    auto empty = acl_workspace_info(0);
    assert(empty.device == 0 && empty.current_bytes == 0 && queries == 0 && drains == 0);
    assert(workspace_state() == nullptr && !lock_depth);
    assert(rejects([] { acl_workspace_info(-1); }));
    void* a = mallocWorkSpace(100);
    auto one = acl_workspace_info(0);
    assert(one.current_bytes == 128 && one.current_address == (int64)(uintptr_t)a);
    assert(one.allocator_name == first.name() && one.allocator_device == 0 && one.allocator_is_device);
    assert(one.allocation_id == 1 && one.stream_address == 0x123);
    int before_waits = waits;
    assert(mallocWorkSpace(65) == a && first.allocs == 1 && waits == before_waits);
    // Growth frees via the prior owner, even after executor allocator changes.
    executor.temp_allocator = &second;
    void* b = mallocWorkSpace(300);
    assert(first.frees == 1 && first.gcs == 1 && second.allocs == 1);
    assert(acl_workspace_info(0).current_bytes == 320);
    graphs = 1;
    int before_drains = drains, before_queries = queries, before_frees = second.frees;
    assert(rejects([] { acl_release_workspace(0); }));
    assert(drains == before_drains && queries == before_queries && second.frees == before_frees);
    executor.temp_allocator = &first;
    mallocWorkSpace(600);
    auto captured = acl_workspace_info(0);
    assert(captured.current_bytes == 608 && captured.retired_count == 1 && captured.retired_bytes == 320);
    assert(captured.live_graph_count == 1 && second.held.count(b));
    graphs = 0;
    acl_workspace_release_retired();
    assert(second.frees == 1 && second.gcs == 1);
    assert(acl_workspace_info(0).current_bytes == 608);
    // A synchronization failure leaves the original owner and storage intact.
    failed_wait = true;
    assert(rejects([] { acl_release_workspace(0); }));
    assert(acl_workspace_info(0).current_bytes == 608 && first.held.size() == 1);
    failed_wait = false;
    selected = 1;
    assert(rejects([] { acl_release_workspace(0); }));
    assert(acl_workspace_info(0).current_bytes == 608);
    selected = 0;
    // Pending work drains before the entry lock; only scratch is discarded.
    std::vector<int> live_parameter{1, 2, 3}, live_gradient{4, 5, 6};
    auto parameter_before = live_parameter, gradient_before = live_gradient;
    pending = true;
    acl_release_workspace(0);
    auto released = acl_workspace_info(0);
    assert(!pending && released.current_bytes == 0 && !released.current_address && first.held.empty());
    assert(live_parameter == parameter_before && live_gradient == gradient_before);
    assert(released.allocator_name.empty() && released.retired_count == 0 && !lock_depth);
    mallocWorkSpace(900);
    assert(acl_workspace_info(0).current_bytes == 928);
    acl_release_workspace(0);
    assert(first.held.empty() && second.held.empty());
    return 0;
}
}
int main() { return jittor::run(); }
'''
            put('test.cc', harness)
            executable = base / 'workspace-host-test'
            built = subprocess.run([compiler, '-std=c++14', '-DIS_ACL', '-I', str(base), str(base / 'test.cc'), '-o', str(executable)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(executable)], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)


if __name__ == '__main__':
    unittest.main()
