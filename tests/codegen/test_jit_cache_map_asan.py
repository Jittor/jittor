# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""The jit cache tables must not keep views into storage they do not own.

``utils/jit_cache_map.h`` replaced ``string_view_map``, whose keys were
``string_view``s into a ``vector<string>`` it appended to.  A string of 15
characters or fewer keeps its characters *inside* the string object with
libstdc++'s small-string optimisation, so every reallocation of that vector
moved those characters and freed the block they had been in -- and left every
key already in the hash map pointing into freed memory.

That is not something a comment can be trusted to keep fixed, so it is checked:
the header is compiled on its own under ``-fsanitize=address`` and the scenario
is run.  The second case compiles the pattern that used to be there and asserts
that ASan *does* report it, because a memory checker that would pass either way
proves nothing about the first case.

The header is deliberately dependent on nothing but ``common.h`` and the one
``jit_cache_size`` flag, which is what makes compiling it standalone possible;
the case below supplies that one symbol.  If this file ever stops building,
the reason is almost certainly a new ``#include`` in the header.

Run::  python -m pytest tests/codegen/test_jit_cache_map_asan.py
"""

import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

#: The scenario, once against the real header and once against the pattern it
#: replaced.  Short keys and enough of them to force the holder vector to
#: reallocate several times; the churn afterwards reuses and overwrites what
#: was freed, so a stale key reads scrambled bytes instead of bytes that happen
#: to have survived.
CURRENT = r"""
#include <cstdio>
#include <string>
#include <vector>
#include "utils/jit_cache_map.h"

// The header's only symbol dependency; op.cc owns it in a real build.
namespace jittor { int jit_cache_size = 4096; }

int main() {
    jittor::jit_cache_map<int> table;
    table.capacity = 1u << 20;
    const int n = 4096;
    for (int i = 0; i < n; i++)
        table[std::string("k") + std::to_string(i)] = i;
    std::vector<std::vector<char> > churn;
    for (int i = 0; i < 64; i++) churn.push_back(std::vector<char>(1 << 16, (char)0xa5));
    int missing = 0;
    for (int i = 0; i < n; i++) {
        std::string key = std::string("k") + std::to_string(i);
        int* found = table.find(key);
        if (!found || *found != i) missing++;
        int* found_zc = table.find(key.data(), key.size());
        if (!found_zc || *found_zc != i) missing++;
    }
    // Zero-copy lookup on a non-owning stack buffer (not NUL-terminated) must
    // match existing keys and return nullptr for prefixes/misses.
    const char probe[] = {'k', '4', '2', 'X'};
    int* zc_hit = table.find(probe, 3);
    int* zc_miss = table.find(probe, 4);
    if (!zc_hit || *zc_hit != 42 || zc_miss != nullptr) missing++;
    printf("entries=%zu missing=%d\n", table.size(), missing);
    jittor::jit_cache_map<int> bounded;
    bounded.capacity = 8;
    for (int i = 0; i < 1000; i++)
        bounded[std::string("k") + std::to_string(i)] = i;
    int bounded_bad = 0;
    for (int i = 992; i < 1000; i++) {
        std::string key = std::string("k") + std::to_string(i);
        int* found = bounded.find(key.data(), key.size());
        if (!found || *found != i) bounded_bad++;
    }
    printf("bounded=%zu bounded_bad=%d\n", bounded.size(), bounded_bad);
    return (missing != 0 || bounded.size() > 8 || bounded_bad != 0) ? 1 : 0;
}
"""

PREDECESSOR = r"""
#include <cstdio>
#include <string>
#include <vector>
#include <unordered_map>
#include <experimental/string_view>

using std::string;
using std::vector;
using std::experimental::string_view;

// python/jittor/src/utils/string_view_map.h as of f5a0ec5a1, verbatim.
template<class T>
struct string_view_map {
    typedef typename std::unordered_map<string_view, T> umap_t;
    typedef typename umap_t::iterator iter_t;
    umap_t umap;
    vector<string> holder;

    iter_t find(string_view sv) { return umap.find(sv); }
    iter_t begin() { return umap.begin(); }
    iter_t end() { return umap.end(); }
    const T& at(string_view sv) { return umap.at(sv); }
    size_t size() { return umap.size(); }

    T& operator[](string_view sv) {
        auto iter = find(sv);
        if (iter != end()) return iter->second;
        holder.emplace_back(sv);
        string_view nsv = holder.back();
        return umap[nsv];
    }
};

int main() {
    string_view_map<int> table;
    const int n = 4096;
    for (int i = 0; i < n; i++)
        table[string("k") + std::to_string(i)] = i;
    int missing = 0;
    for (int i = 0; i < n; i++) {
        auto iter = table.find(string("k") + std::to_string(i));
        if (iter == table.end() || iter->second != i) missing++;
    }
    printf("entries=%zu missing=%d\n", table.size(), missing);
    return 0;
}
"""


RETIRED_UNLOCKED = r"""
#include <cstdio>
#include <memory>
#include <string>
#include "utils/jit_cache_map.h"

namespace jittor { int jit_cache_size = 4; }

struct Token {
    jittor::jit_cache_map<std::shared_ptr<Token>>* table;
    int* total_dtors;
    int* locked_dtors;
    int* reentrant_ok;
    Token(jittor::jit_cache_map<std::shared_ptr<Token>>* t, int* tot, int* lck, int* re)
        : table(t), total_dtors(tot), locked_dtors(lck), reentrant_ok(re) {}
    ~Token() {
        (*total_dtors)++;
        if (table->lock.test_and_set(std::memory_order_acquire)) {
            (*locked_dtors)++;
            return;
        }
        table->lock.clear(std::memory_order_release);
        (void)table->size();
        (void)table->contains("absent");
        (*reentrant_ok)++;
    }
};

struct DirectHandle {
    jittor::jit_cache_map<DirectHandle>* table = nullptr;
    int* total_dtors = nullptr;
    int* locked_dtors = nullptr;
    bool active = false;

    DirectHandle() = default;
    DirectHandle(jittor::jit_cache_map<DirectHandle>* t, int* tot, int* lck)
        : table(t), total_dtors(tot), locked_dtors(lck), active(true) {}
    DirectHandle(const DirectHandle&) = delete;
    DirectHandle& operator=(const DirectHandle&) = delete;
    DirectHandle(DirectHandle&& o) noexcept
        : table(o.table), total_dtors(o.total_dtors), locked_dtors(o.locked_dtors), active(o.active) {
        o.active = false;
    }
    DirectHandle& operator=(DirectHandle&& o) noexcept {
        if (this != &o) {
            reset();
            table = o.table;
            total_dtors = o.total_dtors;
            locked_dtors = o.locked_dtors;
            active = o.active;
            o.active = false;
        }
        return *this;
    }
    void reset() {
        if (!active) return;
        active = false;
        (*total_dtors)++;
        if (table->lock.test_and_set(std::memory_order_acquire)) {
            (*locked_dtors)++;
        } else {
            table->lock.clear(std::memory_order_release);
            (void)table->size();
        }
    }
    ~DirectHandle() { reset(); }
};

struct OwningDefault {
    static std::atomic_flag* active_lock;
    static int locked_dtors;
    static int unlocked_dtors;
    int val = 7;
    bool owns = true;

    OwningDefault() = default;
    explicit OwningDefault(int v) : val(v), owns(true) {}
    OwningDefault(const OwningDefault& o) : val(o.val), owns(true) {}
    OwningDefault& operator=(const OwningDefault& o) {
        release();
        val = o.val;
        owns = true;
        return *this;
    }
    OwningDefault(OwningDefault&& o) noexcept : val(o.val), owns(o.owns) { o.owns = false; }
    OwningDefault& operator=(OwningDefault&& o) noexcept {
        if (this != &o) {
            release();
            val = o.val;
            owns = o.owns;
            o.owns = false;
        }
        return *this;
    }
    void release() {
        if (!owns) return;
        owns = false;
        if (!active_lock) return;
        if (active_lock->test_and_set(std::memory_order_acquire)) {
            locked_dtors++;
        } else {
            active_lock->clear(std::memory_order_release);
            unlocked_dtors++;
        }
    }
    ~OwningDefault() { release(); }
};
std::atomic_flag* OwningDefault::active_lock = nullptr;
int OwningDefault::locked_dtors = 0;
int OwningDefault::unlocked_dtors = 0;

struct ClearOnDrop {
    jittor::jit_cache_map<std::shared_ptr<ClearOnDrop>>* table;
    int id;
    bool do_clear;
    ClearOnDrop(jittor::jit_cache_map<std::shared_ptr<ClearOnDrop>>* t, int i, bool c)
        : table(t), id(i), do_clear(c) {}
    ~ClearOnDrop() {
        if (do_clear) table->clear();
    }
};

struct MutateKeyOnDrop {
    std::string* caller_key;
    int id;
    MutateKeyOnDrop(std::string* k, int i) : caller_key(k), id(i) {}
    ~MutateKeyOnDrop() {
        if (caller_key) *caller_key = "changed";
    }
};

int main() {
    int total = 0, locked = 0, reentrant = 0;
    {
        jittor::jit_cache_map<std::shared_ptr<Token>> table;
        table.capacity = 2;
        auto mk = [&]() { return std::make_shared<Token>(&table, &total, &locked, &reentrant); };

        // set() overwrite
        table.set("a", mk());
        table.set("a", mk());
        // set() eviction at capacity
        table.set("b", mk());
        table.set("c", mk());
        // operator[] eviction at capacity
        table["d"] = mk();
        // find_copy() miss keeps `out`; hit overwrites caller-held last reference unlocked
        {
            auto out = mk();
            const Token* orig = out.get();
            if (table.find_copy("missing", out) || out.get() != orig) return 2;
            if (!table.find_copy("d", out) || out.get() == orig) return 2;
        }
        // direct multi-entry evict_down_to() retains newest survivor "g"
        table.capacity = 5;
        table.set("e", mk());
        table.set("f", mk());
        table.set("g", mk());
        table.evict_down_to(1);
        if (table.size() != 1 || !table.contains("g") || table.contains("f")) return 3;
        // clear()
        table.clear();
        if (table.size() != 0) return 4;
    }

    int d_total = 0, d_locked = 0;
    {
        jittor::jit_cache_map<DirectHandle> dtable;
        dtable.capacity = 2;
        dtable.set("x", DirectHandle(&dtable, &d_total, &d_locked));
        dtable.set("x", DirectHandle(&dtable, &d_total, &d_locked));
        dtable.set("y", DirectHandle(&dtable, &d_total, &d_locked));
        dtable.set("z", DirectHandle(&dtable, &d_total, &d_locked));
        dtable["w"] = DirectHandle(&dtable, &d_total, &d_locked);
        dtable.evict_down_to(1);
        dtable.clear();
    }

    // Mutating reentrant destructor calling table.clear() during operator[] eviction
    {
        jittor::jit_cache_map<std::shared_ptr<ClearOnDrop>> mtable;
        mtable.capacity = 1;
        mtable.set("old", std::make_shared<ClearOnDrop>(&mtable, 1, true));
        mtable["fresh"] = std::make_shared<ClearOnDrop>(&mtable, 2, false);
        std::shared_ptr<ClearOnDrop> got;
        if (mtable.size() != 1 || !mtable.find_copy("fresh", got) || !got || got->id != 2)
            return 5;
    }

    // Evicted destructor mutating caller's key string during operator[] eviction
    {
        jittor::jit_cache_map<std::shared_ptr<MutateKeyOnDrop>> ktable;
        ktable.capacity = 1;
        std::string key = "fresh";
        ktable.set("old", std::make_shared<MutateKeyOnDrop>(&key, 1));
        ktable[key] = std::make_shared<MutateKeyOnDrop>(nullptr, 2);
        std::shared_ptr<MutateKeyOnDrop> got;
        if (key != "changed" || ktable.size() != 1
                || !ktable.contains("fresh") || ktable.contains("changed")
                || !ktable.find_copy("fresh", got) || !got || got->id != 2)
            return 9;
    }

    // Owning default-constructed copyable type in find_copy(): zero locked destructors
    {
        jittor::jit_cache_map<OwningDefault> otable;
        otable.capacity = 4;
        OwningDefault::active_lock = &otable.lock;
        OwningDefault::locked_dtors = 0;
        OwningDefault::unlocked_dtors = 0;
        otable.set("k", OwningDefault(42));
        OwningDefault out(99);
        if (otable.find_copy("nope", out) || out.val != 99) return 6;
        if (!otable.find_copy("k", out) || out.val != 42) return 7;
        otable.clear();
        OwningDefault::active_lock = nullptr;
        if (OwningDefault::locked_dtors != 0 || OwningDefault::unlocked_dtors == 0)
            return 8;
    }

    printf("shared_total=%d shared_locked=%d reentrant=%d direct_total=%d direct_locked=%d owning_locked=%d\n",
           total, locked, reentrant, d_total, d_locked, OwningDefault::locked_dtors);
    if (total != 9 || locked != 0 || reentrant != 9 || d_total != 5 || d_locked != 0)
        return 1;
    return 0;
}
"""

def _asan_toolchain_available(compiler):
    """Probe whether `compiler -fsanitize=address` can build a trivial binary."""
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        probe_cc = scratch / "probe.cc"
        probe_cc.write_text("int main() { return 0; }\n", encoding="utf-8")
        probe = subprocess.run(
            [compiler, "-std=c++14", "-fsanitize=address", str(probe_cc), "-o", str(scratch / "probe")],
            capture_output=True, text=True, timeout=60,
        )
        return probe.returncode == 0, probe.stdout + probe.stderr


def _compile_and_run(source, extra_includes=(), allow_build_skip=False):
    """Build `source` with ASan and run it; None if ASan is unavailable."""
    compiler = os.environ.get("CXX", "g++")
    ok, probe_out = _asan_toolchain_available(compiler)
    if not ok:
        return None, probe_out
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        source_path = scratch / "case.cc"
        source_path.write_text(source, encoding="utf-8")
        binary = scratch / "case"
        command = [compiler, "-std=c++14", "-g", "-O0", "-fsanitize=address",
                   str(source_path), "-o", str(binary)]
        for include in extra_includes:
            command += ["-I" + str(include)]
        build = subprocess.run(command, capture_output=True, text=True,
                               timeout=300)
        if build.returncode != 0:
            if allow_build_skip:
                return None, build.stdout + build.stderr
            raise AssertionError("ASan build failed:\n" + build.stdout + build.stderr)
        # Leaks are not what this looks for, and the predecessor case leaks by
        # construction. The link-order check is about LD_PRELOAD hygiene and
        # trips on a machine whose /etc/ld.so.preload injects a system library
        # ahead of the runtime; it says nothing about the table under test.
        environment = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:verify_asan_link_order=0")
        run = subprocess.run([str(binary)], capture_output=True, text=True,
                             timeout=300, env=environment)
        return run, run.stdout + run.stderr


class TestJitCacheMapUnderAsan(unittest.TestCase):
    def test_the_current_table_is_clean_under_asan(self):
        run, output = _compile_and_run(
            CURRENT, (SRC, sysconfig.get_path("include")))
        if run is None:
            self.skipTest("could not build with -fsanitize=address:\n" + output)
        self.assertNotIn("AddressSanitizer", output)
        self.assertIn("missing=0", output)
        self.assertIn("bounded=8 bounded_bad=0", output)
        self.assertEqual(run.returncode, 0, output)

    def test_retired_values_are_destroyed_after_lock_release_under_asan(self):
        run, output = _compile_and_run(
            RETIRED_UNLOCKED, (SRC, sysconfig.get_path("include")))
        if run is None:
            self.skipTest("could not build with -fsanitize=address:\n" + output)
        self.assertNotIn("AddressSanitizer", output)
        self.assertIn("shared_total=9 shared_locked=0 reentrant=9", output)
        self.assertIn("direct_total=5 direct_locked=0 owning_locked=0", output)
        self.assertEqual(run.returncode, 0, output)

    def test_the_predecessor_pattern_is_what_asan_catches(self):
        """The check above would pass on a broken table if ASan were inert."""
        run, output = _compile_and_run(PREDECESSOR, allow_build_skip=True)
        if run is None:
            self.skipTest("could not build with -fsanitize=address:\n" + output)
        self.assertIn("AddressSanitizer", output)
        self.assertIn("heap-use-after-free", output)
        # ASan stops at the first report, so the counting loop is never
        # reached. Built without the checker the same program reports
        # `missing=2017` of 4096 short keys on this box -- the defect is not
        # only visible to a sanitizer.
        self.assertNotEqual(run.returncode, 0, output)


if __name__ == "__main__":
    unittest.main()
