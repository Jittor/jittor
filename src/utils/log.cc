// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <string.h>
#include <signal.h>
#ifndef _WIN32
#include <ucontext.h>
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <iomanip>
#include <thread>
#include <unordered_map>
#include <map>
#include <mutex>
#include <tuple>
#include <cstdint>
#include <fstream>
#include "utils/cross_platform.h"
#include "utils/log.h"
#include "utils/mwsr_list.h"
#include "utils/str_utils.h"

namespace jittor {

// Rate limit for peekCudaErrors (backends/cuda/include/helper_cuda.h).
//
// This used to be `bool peek_logged`: one latch for the whole process, set by
// the first asynchronous CUDA error and never reset, so every later error --
// from any call site, of any kind -- was dropped for the rest of the run. peek
// sits on the teardown and async-free paths (array_op.cc and fetch_op.cc
// destroy their stream and event through it, cuda_dual_allocator through
// cudaLaunchHostFunc), which is exactly where the errors that explain a
// corrupted stream show up: they all came after some earlier, often harmless,
// first error.
//
// A counter per (call site, error code) with power-of-two backoff keeps a hot
// loop from flooding the log while a *new* failure always gets through.
bool peek_should_log(const char* file, int line, unsigned int code, int64_t* nth) {
    // Deliberately never destroyed. peek() runs during teardown, after static
    // destructors have begun; a destroyed table would be worse than a leak.
    static std::mutex* m = new std::mutex();
    static std::map<std::tuple<std::string, int, unsigned int>, int64_t>* counts =
        new std::map<std::tuple<std::string, int, unsigned int>, int64_t>();
    std::lock_guard<std::mutex> lk(*m);
    auto& n = (*counts)[std::make_tuple(std::string(file), line, code)];
    n++;
    if (nth) *nth = n;
    // 1st, 2nd, 4th, 8th ... occurrence of this exact failure
    return (n & (n - 1)) == 0;
}
typedef uint32_t uint;
using string = std::string;
using stringstream = std::stringstream;
using std::move;
template <class Ta, class Tb> using unordered_map = std::unordered_map<Ta,Tb>;

// Build configuration: the flags whose value decides what gets compiled, and
// which therefore belong to the `JT_BUILD_` namespace rather than `JT_`.
//
// This list is the C++ half of the one partition; `_runtime/flag_policy.py`'s
// STARTUP_FLAGS is the Python half, and it is the one the bindings, `jt.config`
// and the cache fingerprint use. Two copies drift, so
// `tests/structure/build/test_env_var_manifest.py` reads both and fails the gate
// when they stop being the same set.
static const char* startup_flag_names[] = {
    "cache_path", "cc_flags", "cc_path", "cc_type", "cuda_archs", "disable_lock",
    "jittor_path", "nvcc_flags", "nvcc_path", "python_path",
};

// The build flags whose value `compiler.py` computes and then assigns (see the
// `flags.cc_path = ...` block at the end of that file). The core must not read
// these from the environment at all, and this is the one contradiction 2.22 is
// named after: `cc_flags` in the environment was *appended* to the compiler's
// flags by `compiler.py` and *replaced* wholesale by the static initializer
// here -- then overwritten again by that same assignment, so the replace was
// silently dead while the two documented meanings both looked live. There is
// exactly one reader of `JT_BUILD_CC_FLAGS` now, `compiler.py`, and it appends.
//
// `disable_lock` is deliberately not in this list: `src/lock.cc` reads it and
// Python never pushes a value in, so it stays configurable as
// `JT_BUILD_DISABLE_LOCK`.
static const char* compiler_owned_flag_names[] = {
    "cache_path", "cc_flags", "cc_path", "cc_type", "cuda_archs",
    "jittor_path", "nvcc_flags", "nvcc_path", "python_path",
};

bool is_startup_flag(const string& flag_name) {
    for (auto name : startup_flag_names)
        if (flag_name == name) return true;
    return false;
}

static bool is_compiler_owned_flag(const string& flag_name) {
    for (auto name : compiler_owned_flag_names)
        if (flag_name == name) return true;
    return false;
}

// Not a static object: flags are initialized by static initializers in other
// translation units, whose order relative to this one is unspecified. A
// function-local static is constructed on first use, which is the first lookup.
vector<EnvFlagSource>& env_flag_sources() {
    static vector<EnvFlagSource>* sources = new vector<EnvFlagSource>();
    return *sources;
}

string flag_env_name(const string& flag_name) {
    string name = is_startup_flag(flag_name) ? "JT_BUILD_" : "JT_";
    for (char c : flag_name)
        name += (char)std::toupper((unsigned char)c);
    return name;
}

const char* lookup_flag_env(const char* flag_name, string* env_name) {
    string flag = flag_name;
    string prefixed = flag_env_name(flag);
    if (env_name) *env_name = prefixed;
    if (is_compiler_owned_flag(flag)) return NULL;
    if (auto value = getenv(prefixed.c_str())) {
        env_flag_sources().push_back({flag, prefixed, value, false});
        return value;
    }
    // A flag name with no `_` is an ordinary English word. `export debug=1` or
    // `export name=x` in a shell is overwhelmingly likely to be about something
    // other than jittor, so the unprefixed form of such a name is never read --
    // there is no deprecation path for it, only the prefixed name.
    if (flag.find('_') == string::npos) return NULL;
    if (auto value = getenv(flag.c_str())) {
        if (env_name) *env_name = flag;
        env_flag_sources().push_back({flag, flag, value, true});
        return value;
    }
    return NULL;
}

template<> string get_from_env(const char* name, const string& _default) {
    auto s = lookup_flag_env(name, nullptr);
    if (s == NULL) return _default;
    return string(s);
}

uint32_t get_tid() {
    stringstream ss;
    ss << std::this_thread::get_id();
    uint32_t id = static_cast<uint32_t>(std::stoull(ss.str()));
    return id;
}

static bool supports_color() {
    const char* const no_color = getenv("NO_COLOR");
    if (no_color != NULL && no_color[0] != '\0') return false;
    const char* const force_color = getenv("FORCE_COLOR");
    if (force_color != NULL && force_color[0] != '\0' && strcmp(force_color, "0") != 0)
        return true;
    const char* const clicolor_force = getenv("CLICOLOR_FORCE");
    if (clicolor_force != NULL && clicolor_force[0] != '\0' && strcmp(clicolor_force, "0") != 0)
        return true;
    #ifdef _WIN32
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut == INVALID_HANDLE_VALUE) return 0;

    DWORD dwMode = 0;
    if (!GetConsoleMode(hOut, &dwMode)) return 0;

    dwMode |= ENABLE_VIRTUAL_TERMINAL_PROCESSING;
    if (!SetConsoleMode(hOut, dwMode)) return 0;
    return 1;

    #else
    if (!isatty(STDERR_FILENO)) return false;
    const char* const term = getenv("TERM");
    if (term == NULL || term[0] == '\0' || !strcmp(term, "dumb"))
        return false;
    string t(term);
    if (t.find("color") != string::npos || t.find("256") != string::npos
            || t.find("direct") != string::npos || t.find("ansi") != string::npos)
        return true;
    return !strcmp(term, "xterm") ||
        !strcmp(term, "screen") ||
        !strcmp(term, "tmux") ||
        !strcmp(term, "linux") ||
        !strcmp(term, "cygwin") ||
        !strcmp(term, "alacritty") ||
        !strcmp(term, "kitty") ||
        !strcmp(term, "wezterm") ||
        !strcmp(term, "foot") ||
        !strcmp(term, "xterm-ghostty");
    #endif
}
bool g_supports_color = supports_color();
string thread_local thread_name;

struct timeval start_tv;

struct tm get_start_tm() {
    gettimeofday (&start_tv, NULL);
    time_t t = start_tv.tv_sec;
    return *localtime(&t);
}

struct tm start_tm = get_start_tm();

void print_prefix(std::ostream* out) {
    struct timeval tv;
    gettimeofday (&tv, NULL);
    struct tm lt = start_tm;
    auto dt = tv.tv_sec - start_tv.tv_sec;
    lt.tm_sec += dt;
    lt.tm_min += lt.tm_sec / 60; lt.tm_sec %= 60;
    lt.tm_hour += lt.tm_min / 60; lt.tm_min %= 60;
    // localtime is slow, cache time call
    if (lt.tm_hour >= 24) {
        start_tm = get_start_tm();
        tv = start_tv;
        lt = start_tm;
    }
    
    auto usecs = tv.tv_usec;
    
    thread_local uint32_t tid = get_tid()%100;
    
    #define PRINT_W2(x) \
        char('0'+(x)/10%10) << char('0'+(x)%10)
    #define PRINT_W6(x) \
        PRINT_W2((x)/10000) << PRINT_W2((x)/100) << PRINT_W2(x)
    
    *out << PRINT_W2(1+lt.tm_mon)
        << PRINT_W2(lt.tm_mday) << ' '
        << PRINT_W2(lt.tm_hour) << ':'
        << PRINT_W2(lt.tm_min) << ':'
        << PRINT_W2(lt.tm_sec) << "."
        << PRINT_W6(usecs) << ' '
        << PRINT_W2(tid);
    if (thread_name.size())
        *out << ":" << thread_name;
    *out << ' ';
}

#ifdef LOG_ASYNC
MWSR_LIST(log, std::ostringstream);
#endif
DECLARE_FLAG(int, log_sync);

std::mutex sync_log_m;
std::mutex sync_log_capture;
std::vector<std::map<string,string>> logs;
int log_capture_enabled = 0;

void log_capture(const string& s) {
    // find [ and ]
    uint i=0;
    while (i+2<s.size() && !(s[i]=='[' && s[i+2]==' ')) i++;
    ASSERT(i+2<s.size());
    uint j=i;
    while (j<s.size() && s[j]!=']') j++;
    ASSERT(j<s.size());
    // find all spaces
    std::vector<uint> spaces;
    spaces.reserve(5);
    for (uint k=i; k<j; k++)
        if (s[k]==' ') spaces.push_back(k);
    ASSERT(spaces.size()==4 || spaces.size()==5);
    std::map<string, string> log;
    log["level"] = s.substr(i+1, spaces[0]-i-1);
    log["verbose"] = spaces.size()==4 ? "0" : s.substr(spaces[3]+2, spaces[4]-spaces[3]-2);
    // split asdad.cc:asd
    uint l = spaces.back();
    while (l<j && s[l]!=':') l++;
    ASSERT(l<j);
    log["name"] = s.substr(spaces.back()+1, l-spaces.back()-1);
    log["lineno"] = s.substr(l+1, j-l-1);
    j++;
    if (j<s.size() && s[j]==' ') j++;
    uint end = s.size()-1;
    if (s[end]=='\n') end--;
    if (s[end-2]=='\033') end-=3;
    log["msg"] = s.substr(j, end-j+1);
    {
        std::lock_guard<std::mutex> lg(sync_log_capture);
        logs.emplace_back(std::move(log));
    }
}

DECLARE_FLAG(int, log_silent);

void send_log(std::ostringstream&& out, char level, int verbose) {
    if (log_capture_enabled)
        log_capture(out.str());
    if ((level=='i' || level=='w') && log_silent) return;
    if (!log_sync) {
        #if LOG_ASYNC
        mwsr_list_log::push(move(out));
        #endif
    } else {
        std::lock_guard<std::mutex> lk(sync_log_m);
        // std::cerr << "[SYNC]";
        std::cerr << _to_winstr(out.str());
        std::cerr.flush();
    }
}

void flush_log() {
    if (!log_sync) {
        #if LOG_ASYNC
        mwsr_list_log::flush();
        #endif
    } else {
        std::cerr.flush();
    }
}

void log_capture_start() { log_capture_enabled=1; }
void log_capture_stop() { log_capture_enabled=0; }
std::vector<std::map<string,string>> log_capture_read() {
    return move(logs);
}

void log_exiting();

// Read and written from a signal handler, so `volatile sig_atomic_t`: plain
// bool/int gives the compiler licence to cache or tear them across the
// interruption, and nothing else in the language says "this can change under
// you at any instruction".
volatile sig_atomic_t exited = 0;
volatile sig_atomic_t segfault_happen = 0;
static int _pid = getpid();
vector<void(*)()> sigquit_callback;

// The cleanup callbacks are registered from three places that do not share a
// thread and do not share a lifetime:
//
//  - the event queue worker's constructor, which runs during static
//    initialisation, before `main`;
//  - `get_resources`, on whichever thread first touches a side stream;
//  - `start_trace_helper`.
//
// and drained by `core.cleanup()` from the main thread at exit. That rules out
// a namespace-scope vector and mutex: a static constructor can push before
// either is constructed, which is undefined behaviour on uninitialised storage
// and corrupts the heap rather than failing. Function-local statics are
// constructed on first use (thread-safely, C++11) and destroyed in reverse
// order of use, which is what this needs. The lock also keeps a registration
// from reallocating the vector under the exit walk's iterators.
static vector<void(*)()>& cleanup_callbacks() {
    // Deliberately never destroyed. Two independent exit paths drain this list
    // -- `core.cleanup()` from python's atexit and `log_exiting` from a
    // std::atexit in this file -- and a static object is destroyed in an order
    // that only the linker knows, relative to both. Leaking it means whichever
    // drain runs last still finds a live, empty vector instead of freed
    // storage; the process is exiting, so there is nothing to reclaim.
    static vector<void(*)()>* callbacks = new vector<void(*)()>();
    return *callbacks;
}

static std::mutex& cleanup_callback_mutex() {
    static std::mutex* mutex = new std::mutex();
    return *mutex;
}

void (*before_flag_set)(const char* name) = nullptr;

void register_cleanup_callback(void (*cb)()) {
    std::lock_guard<std::mutex> guard(cleanup_callback_mutex());
    cleanup_callbacks().push_back(cb);
}

vector<void(*)()> take_cleanup_callbacks() {
    std::lock_guard<std::mutex> guard(cleanup_callback_mutex());
    return move(cleanup_callbacks());
}
int64 last_q_time;

string& get_thread_name() {
    return thread_name;
}

static std::atomic<UserWarningHook> user_warning_hook{nullptr};
void set_user_warning_hook(UserWarningHook hook) { user_warning_hook.store(hook); }
void user_warning(const string& message) {
    auto hook = user_warning_hook.load();
    if (hook && hook(message)) return;
    LOGw << message;
}

#ifdef _WIN32
void handle_signal(int signal) {
    std::cerr << "Caught SIGNAL " << signal << ", quick exit";
    std::cerr.flush();
    abort();
}
#else
static inline void do_exit() {
    #ifdef __APPLE__
    _Exit(1);
    #else
    std::quick_exit(1);
    #endif
}

// Writing from a signal handler: write(2) only, no allocation, no stdio.
//
// The handlers below reach LOGe and std::cerr, neither of which is
// async-signal-safe, and then leave through do_exit() -- quick_exit does not
// flush stdio. A message written that way is composed and then thrown away, so
// the process appears to vanish without saying anything. These two write
// straight to fd 2, which survives quick_exit and cannot deadlock against a
// malloc the signal interrupted.
static void sig_write(const char* s) {
    if (!s) return;
    size_t n = 0;
    while (s[n]) n++;
    ssize_t written = write(2, s, n);
    (void)written;
}

static void sig_write_ptr(const void* p) {
    static const char digits[] = "0123456789abcdef";
    char buffer[2 + sizeof(void*) * 2];
    buffer[0] = '0';
    buffer[1] = 'x';
    uintptr_t v = (uintptr_t)p;
    for (size_t i = 0; i < sizeof(void*) * 2; i++)
        buffer[2 + sizeof(void*) * 2 - 1 - i] = digits[(v >> (4 * i)) & 0xf];
    ssize_t written = write(2, buffer, sizeof(buffer));
    (void)written;
}

static void sig_write_int(int value) {
    char buffer[24];
    int i = sizeof(buffer);
    bool negative = value < 0;
    unsigned magnitude = negative ? -(unsigned)value : (unsigned)value;
    if (!magnitude) buffer[--i] = '0';
    while (magnitude) {
        buffer[--i] = (char)('0' + magnitude % 10);
        magnitude /= 10;
    }
    if (negative) buffer[--i] = '-';
    ssize_t written = write(2, buffer + i, sizeof(buffer) - i);
    (void)written;
}

void segfault_sigaction(int signal, siginfo_t *si, void *arg) {
    if (signal == SIGQUIT) {
        if (_pid == getpid()) {
            sig_write("Caught SIGQUIT\n");
            int64 now = clock();
            if (now > last_q_time && last_q_time+CLOCKS_PER_SEC/10 > now) {
                last_q_time = now;
                sig_write("GDB attach...\n");
                breakpoint();
            } else {
                last_q_time = now;
                for (auto f : sigquit_callback)
                    f();
            }
        }
        return;
    }
    if (signal == SIGCHLD) {
        // A child died from a signal rather than exiting.
        //
        // This used to quick_exit the whole process, which is wrong twice
        // over. It fired for ANY child, including every child jittor did not
        // start -- a test's deliberately crashing subprocess, an embedding
        // host's own children -- so an unrelated child's segfault killed the
        // parent. And the explanation never arrived: LOGe buffers, quick_exit
        // does not flush, so what the user saw was the parent disappearing in
        // silence. That is exactly backwards, because a child dying by signal
        // is the case that most needs to be reported.
        //
        // Report it and return. Whoever started the child is already checking:
        // run_cmd below CHECKs the return code (with the overcommit/OOM hint
        // this message used to carry), and every other launch site is Python
        // code with the child's returncode in hand. An out-of-memory compiler
        // still fails loudly -- now with a traceback pointing at the command.
        if (si->si_code != CLD_EXITED && si->si_status != SIGTERM &&
            _pid == getpid()) {
            sig_write("[jittor] a child process was killed by signal ");
            sig_write_int(si->si_status);
            sig_write(" (si_code=");
            sig_write_int(si->si_code);
            sig_write("). If it was a compiler, this is usually out of memory:"
                      " reduce the worker size"
                      " (use_parallel_op_compiler) or raise the memory limit.\n");
        }
        return;
    }
    if (exited) do_exit();
    sig_write("Caught segfault at address ");
    sig_write_ptr(si->si_addr);
    sig_write(", thread_name: '");
    // thread_name is a std::string owned by this thread; reading its bytes
    // allocates nothing.
    sig_write(thread_name.c_str());
    sig_write("'\n");
#if defined(__linux__) && !defined(_WIN32)
    // Recover the faulting PC from the ucontext. backtrace() cannot unwind past
    // the signal frame, so this is the only thing that names where the fault
    // actually happened -- but turning it into a symbol needs dladdr, which
    // takes the loader lock and can allocate. Both the addresses and the
    // symbolization now go to a process forked before the crash.
    {
        void* fault_pc = nullptr;
        void* caller_pc = nullptr;
        if (arg) {
            ucontext_t* uc = (ucontext_t*)arg;
            #if defined(__aarch64__)
                fault_pc = (void*)uc->uc_mcontext.pc;
                // return addr -> the CALLER, revealed when PC==0, i.e. a jump
                // through a null function pointer
                caller_pc = (void*)uc->uc_mcontext.regs[30];   // x30 / LR
            #elif defined(__x86_64__) && defined(REG_RIP)
                fault_pc = (void*)uc->uc_mcontext.gregs[REG_RIP];
            #endif
        }
        if (!fault_pc)
            sig_write("Fault PC is NULL (jump through a null function pointer)\n");
        if (!exited)
            print_trace_from_signal(signal, fault_pc, caller_pc);
    }
#endif
    // There used to be a special case here for a fault inside the jit key
    // buffer's mprotect'ed guard page ("Accessing protect pages, maybe jit_key
    // too long"). That page was how an over-long jit key was detected: there
    // was no length check anywhere, so the only thing that stopped a runaway
    // key was hitting PROT_NONE -- which meant a recoverable condition was
    // reported from a signal handler and killed the process. `JitKey::reserve`
    // checks the length now and raises a catchable error (3.02), so there is
    // no guard page and nothing here to recognise.
    if (!exited) {
        exited = 1;
        if (signal == SIGSEGV) {
            sig_write("Segfault, exit\n");
        } else {
            sig_write("Get signal ");
            sig_write_int(signal);
            sig_write(", exit\n");
        }
    }
    segfault_happen = 1;
    // _exit, not exit: exit() runs atexit handlers and static destructors --
    // including cleanup_callback, which frees device memory -- while the other
    // threads of a process that just faulted are still running. That turned a
    // crash report into a hang or a second crash often enough to be the reason
    // a segfault sometimes produced no report at all.
    _exit(1);
}
#endif

int register_sigaction() {
    // Allow a host process to keep its own fault handling (e.g. Python's
    // faulthandler, or a debugger, in a Ray actor / embedded runtime). Jittor's
    // segfault handler otherwise overrides the host's and -- since it forks
    // addr2line/gdb from inside the handler and then quick_exits -- can mask the
    // real crash and leave no usable trace. Opt out entirely with
    // JT_NO_SIGNAL_HANDLER=1.
    if (getenv("JT_NO_SIGNAL_HANDLER") != nullptr)
        return 0;
#ifdef _WIN32
    signal(SIGTERM, handle_signal);
    // signal(SIGABRT, handle_signal);
    signal(SIGSEGV, handle_signal);
    signal(SIGFPE, handle_signal);
#else
    // Under MPI (mpirun), let the MPI runtime own fault handling. Jittor's
    // handler both hijacks signals MPI uses internally (SIGBUS/SIGCHLD/SIGILL)
    // and, worse, forks addr2line/gdb from inside the handler (print_trace ->
    // wait4), which deadlocks/segfaults a ranked process. Skip entirely.
    if (getenv("OMPI_COMM_WORLD_SIZE") != nullptr ||
        getenv("PMI_SIZE") != nullptr)
        return 0;
    struct sigaction sa;

    memset(&sa, 0, sizeof(struct sigaction));
    sigemptyset(&sa.sa_mask);
    sa.sa_sigaction = segfault_sigaction;
    sa.sa_flags = SA_SIGINFO;

    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGKILL, &sa, NULL);
    sigaction(SIGSTOP, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
    // SIGINT stays with Python, so Ctrl-C raises KeyboardInterrupt and
    // `finally` blocks run.
    // Under MPI (mpirun), the MPI runtime relies on SIGCHLD/SIGBUS/SIGILL for
    // its own process management and shared-memory transports. Hijacking them
    // makes a benign signal during MPI_Init look like a fatal fault and abort
    // the rank. Leave those to MPI when launched under it.
    //
    // Likewise, when jittor is embedded in a host process that manages its own
    // children -- e.g. a Ray actor running asyncio/aiohttp, which routinely
    // spawns and reaps HTTP-client / subprocess children -- a process-wide
    // SIGCHLD handler that fatally exits on any non-clean child death will kill
    // the host the moment one of ITS unrelated children dies. DISABLE_MULTIPROCESSING
    // means jittor itself spawns no parallel-compile worker pool to monitor, so
    // there is nothing for these handlers to watch; skip them and stay embeddable.
    if (getenv("OMPI_COMM_WORLD_SIZE") == nullptr &&
        getenv("PMI_SIZE") == nullptr &&
        getenv("DISABLE_MULTIPROCESSING") == nullptr) {
        // A Jupyter kernel also owns unrelated child processes. Jittor's
        // SIGCHLD action quick-exits on any child killed by a signal, so
        // installing it there can kill the kernel during otherwise successful
        // parallel compilation. Jupyter already has the same exception above
        // for SIGINT; preserve its SIGCHLD ownership as well.
        if (getenv("JPY_PARENT_PID") == nullptr) {
            struct sigaction chld_sa = sa;
            chld_sa.sa_flags = SA_SIGINFO | SA_RESTART;
            sigaction(SIGCHLD, &chld_sa, NULL);
        }
        sigaction(SIGILL, &sa, NULL);
        sigaction(SIGBUS, &sa, NULL);
    }
    sigaction(SIGQUIT, &sa, NULL);
    // sigaction(SIGABRT, &sa, NULL);
    // Fork the symbolizer now, while the heap is healthy and before anything
    // has gone wrong. Deliberately inside every guard above: a process that
    // opted out of jittor's handlers, or that MPI/Jupyter/Ray owns, gets no
    // extra child either.
    start_trace_helper();
#endif
    return 0;
}

static int log_init() {
    #ifdef _WIN32
    // SetConsoleCP(CP_UTF8);
    // SetConsoleOutputCP(CP_UTF8);
    #endif
    register_sigaction();
    std::atexit(log_exiting);
    return 1;
}

int _log_init = log_init();

void log_main() {
    #ifdef LOG_ASYNC
    mwsr_list_log::reduce([&](const std::ostringstream& out) {
        #ifdef TEST_LOG
        string s = out.str();
        if (s[8] == 'm') std::cerr << s;
        #else
        std::cerr << out.str();
        #endif
    }, [&]() {
        std::cerr.flush();
    });
    #endif
}

unordered_map<uint64_t, int> vprefix_map;
void stream_hash(uint64_t& hash, char c) {
    hash = hash * 257 + (uint8_t)c;
}

DEFINE_FLAG(int, log_sync, 1, "Set log printed synchronously.");
DEFINE_FLAG(int, log_silent, 0, "The log will be completely silent.");
DEFINE_FLAG(int, log_v, 0, "Verbose level of logging");
DEFINE_FLAG_WITH_SETTER(string, log_vprefix, "",
    "Verbose level of logging prefix\n"
    "example: log_vprefix='op=1,node=2,executor.cc:38$=1000'");
void setter_log_vprefix(const string& old_value, const string& value) {
    unordered_map<uint64_t, int> new_map;
    auto& s = value;
    for (uint i=0; i<s.size(); i++) {
        uint j=i;
        while (j<s.size() && s[j]!='=') j++;
        uint k=j;
        while (k<s.size() && s[k]!=',') k++;
        // xxx=dd,...
        // i  j  k
        CHECK(i<j && j+1<k) << "load log_vprefix error:" << s;
        string prefix = s.substr(i,j-i);
        int vnum = std::stoi(s.substr(j+1, k-j-1));
        LOGvv << "Set prefix verbose:" << prefix << "->" << vnum;
        uint64_t phash=0;
        for (char c : prefix) stream_hash(phash, c);
        new_map[phash] = vnum;
        i = k;
    }
    vprefix_map = move(new_map);
}
DEFINE_FLAG_WITH_SETTER(string, log_file, "",
    "log to file, mpi env will add $OMPI_COMM_WORLD_RANK suffix\n");
void setter_log_file(const string& old_value, const string& new_value) {
    if (new_value.size() == 0)
        return;
    string value = new_value;
    auto c = getenv("OMPI_COMM_WORLD_RANK");
    if (c) value += string("_") + c;
    static std::ofstream out;
    out = std::ofstream(value);
    std::cerr.rdbuf(out.rdbuf());
}

bool check_vlog(const char* fileline, int verbose) {
    uint64_t phash=0;
    for (int i=0;; i++) {
        char c = fileline[i];
        if (!c) c = '$';
        stream_hash(phash, c);
        auto iter = vprefix_map.find(phash);
        if (iter != vprefix_map.end())
            return verbose <= iter->second;
        if (c=='$') break;
    }
    return verbose <= log_v;
}

// What to do about a CUDA toolchain mismatch the compiler output shows, or ""
// when it shows none. `output` has had its colour escapes removed.
static string cuda_toolchain_hint(const string& output) {
    if ((output.find("crt/host_config.h") != string::npos &&
         output.find("unsupported") != string::npos) ||
        output.find("__is_assignable") != string::npos)
        return "nvcc does not support this host C++ compiler. Point Jittor at "
               "a g++ that it supports with JT_BUILD_CC_PATH=/path/to/g++, or at "
               "a newer nvcc with JT_BUILD_NVCC_PATH=/path/to/nvcc.";
    if (output.find("crt/math_functions.h") != string::npos &&
        output.find("exception specification is incompatible") != string::npos)
        return "this nvcc's math headers conflict with the system C library's "
               "(cospi/sinpi and friends). Use a newer nvcc with "
               "JT_BUILD_NVCC_PATH=/path/to/nvcc, or install jittor[cuda12], "
               "which brings one.";
    return "";
}

#ifdef _WIN32

string GbkToUtf8(const char *src_str)
{
	int len = MultiByteToWideChar(CP_ACP, 0, src_str, -1, NULL, 0);
	wchar_t* wstr = new wchar_t[len + 1];
	memset(wstr, 0, len + 1);
	MultiByteToWideChar(CP_ACP, 0, src_str, -1, wstr, len);
	len = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, NULL, 0, NULL, NULL);
	char* str = new char[len + 1];
	memset(str, 0, len + 1);
	WideCharToMultiByte(CP_UTF8, 0, wstr, -1, str, len, NULL, NULL);
	string strTemp = str;
	if (wstr) delete[] wstr;
	if (str) delete[] str;
	return strTemp;
}

string Utf8ToGbk(const char *src_str)
{
	int len = MultiByteToWideChar(CP_UTF8, 0, src_str, -1, NULL, 0);
	wchar_t* wszGBK = new wchar_t[len + 1];
	memset(wszGBK, 0, len * 2 + 2);
	MultiByteToWideChar(CP_UTF8, 0, src_str, -1, wszGBK, len);
	len = WideCharToMultiByte(CP_ACP, 0, wszGBK, -1, NULL, 0, NULL, NULL);
	char* szGBK = new char[len + 1];
	memset(szGBK, 0, len + 1);
	WideCharToMultiByte(CP_ACP, 0, wszGBK, -1, szGBK, len, NULL, NULL);
	string strTemp(szGBK);
	if (wszGBK) delete[] wszGBK;
	if (szGBK) delete[] szGBK;
	return strTemp;
}

int system_popen(const char *cmd, const char* cwd, string* captured) {
    HANDLE g_hChildStd_OUT_Rd = NULL;
    HANDLE g_hChildStd_OUT_Wr = NULL;
    SECURITY_ATTRIBUTES saAttr;
    // Set the bInheritHandle flag so pipe handles are inherited.

    saAttr.nLength = sizeof(SECURITY_ATTRIBUTES);
    saAttr.bInheritHandle = TRUE;
    saAttr.lpSecurityDescriptor = NULL;

    // Create a pipe for the child process's STDOUT.
    if (!CreatePipe(&g_hChildStd_OUT_Rd, &g_hChildStd_OUT_Wr, &saAttr, 0))
        LOGf << "StdoutRd CreatePipe error";
    // Ensure the read handle to the pipe for STDOUT is not inherited.
    if (!SetHandleInformation(g_hChildStd_OUT_Rd, HANDLE_FLAG_INHERIT, 0))
        LOGf << "Stdout SetHandleInformation error";

    // Create the child process.
    PROCESS_INFORMATION piProcInfo;
    STARTUPINFO siStartInfo;
    BOOL bSuccess = FALSE;
    // Set up members of the PROCESS_INFORMATION structure.
    ZeroMemory(&piProcInfo, sizeof(PROCESS_INFORMATION));

    // Set up members of the STARTUPINFO structure.
    // This structure specifies the STDIN and STDOUT handles for redirection.
    ZeroMemory(&siStartInfo, sizeof(STARTUPINFO));
    siStartInfo.cb = sizeof(STARTUPINFO);
    siStartInfo.hStdError = g_hChildStd_OUT_Wr;
    siStartInfo.hStdOutput = g_hChildStd_OUT_Wr;
    siStartInfo.dwFlags |= STARTF_USESTDHANDLES;

    // Create the child process.
    bSuccess = CreateProcess(NULL,
                             (char *)cmd,  // command line
                             NULL,         // process security attributes
                             NULL,         // primary thread security attributes
                             TRUE,         // handles are inherited
                             0,            // creation flags
                             NULL,         // use parent's environment
                             cwd,          // use cwd directory
                             &siStartInfo, // STARTUPINFO pointer
                             &piProcInfo); // receives PROCESS_INFORMATION

    // If an error occurs, exit the application.
    if (!bSuccess)
        LOGf << "CreateProcess error";
    // Close handles to the stdin and stdout pipes no longer needed by the child process.
    // If they are not explicitly closed, there is no way to recognize that the child process has ended.
    CloseHandle(g_hChildStd_OUT_Wr);

    DWORD dwRead, dwWritten;
    CHAR chBuf[BUFSIZ];
    HANDLE hParentStdOut = GetStdHandle(STD_OUTPUT_HANDLE);


    string output;
    for (;;)
    {
        bSuccess = ReadFile(g_hChildStd_OUT_Rd, chBuf, BUFSIZ, &dwRead, NULL);
        if (!bSuccess || dwRead == 0)
            break;
        output += string(chBuf, dwRead);

        if (log_v)
            bSuccess = WriteFile(hParentStdOut, chBuf,
                             dwRead, &dwWritten, NULL);
        if (!bSuccess)
            break;
    }
    WaitForSingleObject(piProcInfo.hProcess, INFINITE);
    DWORD ec;
    GetExitCodeProcess(piProcInfo.hProcess, &ec);
    // Close handles to the child process and its primary thread.
    // Some applications might keep these handles to monitor the status
    // of the child process, for example.
    CloseHandle(piProcInfo.hProcess);
    CloseHandle(piProcInfo.hThread);
    // A caller that captures the output reports it itself.
    if (ec && !log_v && !captured)
        LOGe << output;
    if (captured) *captured = output;
    return ec;
}

int system_popen(const char* cmd, const char* cwd) {
    return system_popen(cmd, cwd, nullptr);
}
#else
int system_popen(const char* cmd, const char* cwd, string* captured) {
    char buf[BUFSIZ];
    string cmd2;
    // A sanitizer runtime preloaded into this process is inherited by every
    // child, and nvcc segfaults under one: it dlopens its own components, and
    // the interception breaks that. The compilers are not what is being
    // checked, so the preload is dropped for the child by prefixing `env -u`
    // rather than by editing this process's environment -- the compile workers
    // call this concurrently, where setenv is not safe. Only when the variable
    // is set, so an ordinary run spawns exactly the command it always did.
    // The message locale is pinned to C for the child. Everything this
    // function captures is read back by us -- `is_diagnostic_head` below looks
    // for "error:" to find what a compile failure was about -- and gettext
    // translates exactly those words: to a Chinese shell gcc says
    // `错误：`, no marker matches, and the extractor cannot find the reason it
    // exists to surface. This is the same rule `c_locale_environment` states
    // on the Python side for probes whose output is parsed or hashed.
    // LANGUAGE overrides LC_ALL for translation, and unsetting it is not the
    // same as emptying it, so it is unset. A shell prologue rather than an
    // `env` prefix, so it holds for every command in a pipeline.
    cmd2 = "unset LANGUAGE LC_MESSAGES; LC_ALL=C LANG=C; export LC_ALL LANG; ";
    if (getenv("LD_PRELOAD")) cmd2 += "env -u LD_PRELOAD ";
    cmd2 += cmd;
    cmd2 += " 2>&1 ";
    FILE *ptr = popen(cmd2.c_str(), "r");
    if (!ptr) return -1;
    string output;
    for (;;) {
        errno = 0;
        if (fgets(buf, BUFSIZ, ptr) != NULL) {
            output += buf;
            if (log_v)
                std::cerr << buf;
            continue;
        }
        // A signal without SA_RESTART (such as an unrelated child's SIGCHLD)
        // interrupts the pipe read; closing early via pclose() triggers EPIPE
        // in Clang/hipcc when it flushes diagnostics (exiting with EX_IOERR=74).
        if (errno == EINTR && !feof(ptr)) {
            clearerr(ptr);
            continue;
        }
        break;
    }
    if (output.size()) std::cerr.flush();
    // A wait status, not an exit code: see system_with_check.
    auto ret = pclose(ptr);
    if (captured) *captured = output;
    // A caller that captures the output reports it itself.
    else if (ret && !log_v)
        std::cerr << output;
    return ret;
}

int system_popen(const char* cmd, const char* cwd) {
    return system_popen(cmd, cwd, nullptr);
}
#endif

// Drop ANSI SGR sequences. Jittor compiles with `-fdiagnostics-color=always`,
// so the compiler's output carries escapes; they render in a terminal and are
// unreadable everywhere an exception message actually ends up -- a log file, a
// captured traceback, a bug report pasted into an issue.
static string strip_ansi_escapes(const string& text) {
    string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); i++) {
        if (text[i] != '\033') { out += text[i]; continue; }
        size_t j = i + 1;
        if (j < text.size() && text[j] == '[') {
            j++;
            while (j < text.size() && !(text[j] >= '@' && text[j] <= '~')) j++;
        }
        i = j;  // the loop's ++ steps past the final byte
    }
    return out;
}

template <class Error>
struct ExecutedError : Error, OperatorExecutionError {
    using Error::Error;
};

template <class Error>
[[noreturn]] static void throw_kind(const string& message, bool executed) {
    if (executed) throw ExecutedError<Error>(message);
    throw Error(message);
}

void throw_same_kind(const std::exception& like, const string& message, bool executed) {
    // Most derived first.
    if (dynamic_cast<const UserIndexError*>(&like)) throw_kind<UserIndexError>(message, executed);
    if (dynamic_cast<const UserShapeError*>(&like)) throw_kind<UserShapeError>(message, executed);
    if (dynamic_cast<const UserValueError*>(&like)) throw_kind<UserValueError>(message, executed);
    if (dynamic_cast<const UserLinAlgError*>(&like)) throw_kind<UserLinAlgError>(message, executed);
    if (dynamic_cast<const UserError*>(&like)) throw_kind<UserError>(message, executed);
    if (dynamic_cast<const InternalInvariantError*>(&like))
        throw_kind<InternalInvariantError>(message, executed);
    if (dynamic_cast<const DeviceOutOfMemoryError*>(&like))
        throw_kind<DeviceOutOfMemoryError>(message, executed);
    throw_kind<std::runtime_error>(message, executed);
}

string user_error_message(const string& line, size_t body_start, const string& tail,
                          const char* fileline) {
    auto body = strip_ansi_escapes(line.substr((std::min)(body_start, line.size())));
    size_t begin = body.find_first_not_of(" \n");
    if (begin == string::npos)
        return message_without_log_prefix(line + tail);
    size_t end = body.find_last_not_of(" \n");
    body = body.substr(begin, end - begin + 1);
    string where = string(" (") + fileline + ")";
    if (log_v > 0) where += tail;
    auto first_line_end = body.find('\n');
    if (first_line_end == string::npos) return body + where;
    return body.substr(0, first_line_end) + where + body.substr(first_line_end);
}

// See the declaration in log.h for why an exception must not carry the log
// line's prefix. Two steps, in this order: the colour escapes wrap the prefix,
// so they have to go first for the prefix to be recognisable.
string message_without_log_prefix(const string& message) {
    auto text = strip_ansi_escapes(message);
    // `[f 0911 00:12:17.212067 84 binary_op.cc:426] rest` -> `binary_op.cc:426: rest`
    if (text.size() < 4 || text[0] != '[') return text;
    char level = text[1];
    if (level != 'f' && level != 'e' && level != 'w' && level != 'i') return text;
    auto close = text.find(']');
    // A bound, so a message that merely begins with '[' -- a shape, a list --
    // cannot have an arbitrary span of itself eaten as a prefix.
    if (close == string::npos || close > 120) return text;
    auto inner = text.substr(1, close - 1);
    auto space = inner.rfind(' ');
    if (space == string::npos) return text;
    auto fileline = inner.substr(space + 1);
    // The last field of a real prefix is `file.cc:426`. Without the colon this
    // is not one, and the text is returned untouched.
    if (fileline.find(':') == string::npos) return text;
    auto rest = text.substr(close + 1);
    size_t cut = 0;
    while (cut < rest.size() && (rest[cut] == ' ' || rest[cut] == '\n')) cut++;
    rest = rest.substr(cut);
    return rest.size() ? fileline + ": " + rest : fileline;
}

static bool is_diagnostic_head(const string& line) {
    static const char* markers[] = {
        "error:", "Error:", "ERROR:", "undefined reference",
        "No such file or directory", "ld returned", "Segmentation fault",
        "internal compiler error",
    };
    for (auto marker : markers)
        if (line.find(marker) != string::npos) return true;
    return false;
}

// gcc, clang and nvcc all print `path:line:col: error: text`, then the source
// line, then a caret line, the last two indented. Keeping a head with its
// indented continuation reproduces what a person reads in a terminal.
static bool is_diagnostic_context(const string& line) {
    return line.size() && (line[0] == ' ' || line[0] == '\t');
}

// What a compiler failure is about, pulled out of the noise around it.
//
// This function exists because the message it replaces did not contain the
// reason. Measured on this tree before the change: a one-symbol typo in a
// `jt.code` source produced a 2463-character exception that was almost
// entirely `-I` and `-L` flags, and the compiler's own
// `error: ... was not declared in this scope` appeared in it **zero** times --
// it went to stderr and nowhere else. Anyone who caught the exception, logged
// it, or ran under a harness that captured output instead of a terminal got a
// message with no cause in it at all.
//
// The command line is not in the replacement either. It is the same ~1.5 KB of
// include and library paths on every failure, it is reproducible from the
// build configuration, and `log_v=1` prints it -- so it is a debugging aid,
// not the answer, and it does not belong above the answer.
static string compile_failure_message(const char* cmd, const string& raw_output,
                                      int exit_code) {
    const size_t max_lines = 24;
    auto text = strip_ansi_escapes(raw_output);
    vector<string> lines;
    size_t start = 0;
    while (start <= text.size()) {
        auto stop = text.find('\n', start);
        if (stop == string::npos) {
            if (start < text.size()) lines.push_back(text.substr(start));
            break;
        }
        lines.push_back(text.substr(start, stop - start));
        start = stop + 1;
    }

    vector<string> kept;
    size_t i = 0, elided = 0;
    while (i < lines.size()) {
        if (!is_diagnostic_head(lines[i])) { i++; continue; }
        if (kept.size() >= max_lines) { elided++; i++; continue; }
        kept.push_back(lines[i++]);
        size_t context = 0;
        while (i < lines.size() && context < 3 && is_diagnostic_context(lines[i])) {
            if (kept.size() < max_lines) kept.push_back(lines[i]);
            i++; context++;
        }
    }
    if (kept.empty()) {
        // Nothing matched the shape of a diagnostic. The tail of the output is
        // still the compiler talking, which beats the command line.
        size_t from = lines.size() > max_lines ? lines.size() - max_lines : 0;
        for (size_t k = from; k < lines.size(); k++) kept.push_back(lines[k]);
    }

    string program(cmd);
    if (program.size() && program[0] == '"') {
        auto close = program.find('"', 1);
        program = close == string::npos ? program : program.substr(1, close - 1);
    } else {
        auto space = program.find(' ');
        if (space != string::npos) program = program.substr(0, space);
    }

    string out = "compilation failed with exit code " + std::to_string(exit_code) + ".";
    for (auto& line : kept) { out += "\n  "; out += line; }
    if (elided) out += "\n  ... " + std::to_string(elided) + " further diagnostic(s) elided";
    auto hint = cuda_toolchain_hint(text);
    if (hint.size()) out += "\n\nhint: " + hint;
    out += "\n\ncompiler: " + program +
           "\n(run with JT_LOG_V=1 to see the full command line and output)";
    return out;
}

static const char* out_of_memory_hint =
    "This is usually the system running out of memory. Reduce the number of "
    "parallel compile jobs (export DISABLE_MULTIPROCESSING=1), or allow "
    "overcommit (sudo sysctl vm.overcommit_memory=1).";

void system_with_check(const char* cmd, const char* cwd) {
    string output;
    auto status = system_popen(cmd, cwd, &output);
    if (status == 0) return;
    if (status < 0)
        LOGf << "Could not start the command:" << cmd >> "\n" >> out_of_memory_hint;
#ifndef _WIN32
    if (WIFSIGNALED(status))
        LOGf << "The compiler was killed by signal" << WTERMSIG(status)
            >> ":" << cmd >> "\n" >> out_of_memory_hint;
    int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : status;
#else
    int exit_code = status;
#endif
    LOGf >> compile_failure_message(cmd, output, exit_code);
}

#ifdef LOG_ASYNC
std::thread log_thread(log_main);
#endif

int log_exit = 0;

void log_exiting() {
    if (log_exit) return;
    log_exit = true;
    // Same drain as `core.cleanup()`, through the same accessor: taking the
    // list empties it, so whichever of the two exits runs second does nothing
    // instead of walking storage the other has already released.
    for (auto cb : take_cleanup_callbacks())
        cb();
#ifdef LOG_ASYNC
    mwsr_list_log::stop();
    log_thread.join();
#endif
}

} // jittor


void expect_error(std::function<void()> func) {
    try {
        func();
    } catch (...) {
        return;
    }
    LOGf << "Missing error";
}

#ifdef TEST_LOG

#include <chrono>
#include <assert.h>
#include <streambuf>
#include "test.h"


DEFINE_FLAG (int, nthread, 4, "Number of thread");

void test_log_time(std::ostream* out) {
    int n = 100000;
    auto log_lot = [&]() {
        auto start = std::chrono::high_resolution_clock::now();
        for (int i=0; i<n; i++) {
            LOGvvvv << "log time test" << i;
        }
        auto finish = std::chrono::high_resolution_clock::now();
        auto total_ns =  std::chrono::duration_cast<std::chrono::nanoseconds>(finish-start).count();
        LOGi << "total_ns" << total_ns << "each_ns" << total_ns/n;
        CHECKop(total_ns/n,<=,6500);
    };
    std::list<std::thread> ts;
    for (int i=0; i<nthread; i++) ts.emplace_back(log_lot);
    for (auto& t : ts) t.join();
    CHECKop(jittor::mwsr_list_log::glist.size(),==,nthread+1);
}

void test_main() {
    LOGi << "test log info" << 1;
    LOGw << "test log warning";
    LOGe << "test log error";
    expect_error([&]() { LOGf << "test log fatal"; });
    LOGv << "test v1";
    LOGvv << "test v1";
    LOGvvv << "test v1";
    LOGvvvv << "test v1";
    expect_error([&]() { CHECKop(1,<,0) << "check error"; });
    test_log_time(&std::cerr);
    jittor::log_exiting();
}

#endif
