// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include "core/common.h"
#include "runtime/rematerialization_scope.h"

namespace jittor {

#ifdef HAS_ACCELERATOR
struct EventQueue {
    typedef void(*Func)();

    list<Func> tasks;
    std::mutex mtx;
    std::atomic<size_t> pending_count{0};

    struct Worker {
        Func todo;
        std::condition_variable cv;
        std::mutex mtx;
        std::thread thread;

        static void start();
        static void stop();

        Worker();
        ~Worker();

        inline void run(Func func) {
            {
                std::lock_guard<std::mutex> l(mtx);
                todo = func;
            }
            cv.notify_one();
        }
    } worker;

    inline void flush() {
        if (!PREDICT_BRANCH_NOT_TAKEN(pending_count.load(std::memory_order_acquire) != 0))
            return;
        list<Func> ts;
        {
            std::lock_guard<std::mutex> g(mtx);
            ts = move(tasks);
            pending_count.store(0, std::memory_order_relaxed);
        }
        for (auto func : ts) {
            RematerializationCallbackScope scope;
            func();
        }
    }

    inline void push(Func func) {
        {
            std::lock_guard<std::mutex> g(mtx);
            tasks.push_back(func);
            pending_count.fetch_add(1, std::memory_order_release);
        }
    }
};

EXTERN_LIB EventQueue event_queue;

#endif

} // jittor
