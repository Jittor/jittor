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
        list<Func> todos;
        bool stop_requested = false;
        std::condition_variable cv;
        std::mutex mtx;
        std::thread thread;

        static void start();
        static void stop();

        Worker();
        ~Worker();

        void loop();
        void shutdown();

        inline void run(Func func) {
            {
                std::lock_guard<std::mutex> l(mtx);
                if (func == nullptr) {
                    stop_requested = true;
                } else if (!stop_requested) {
                    todos.push_back(func);
                }
            }
            cv.notify_one();
        }
    } worker;

    inline void flush() {
        if (!PREDICT_BRANCH_NOT_TAKEN(pending_count.load(std::memory_order_acquire) != 0))
            return;
        while (true) {
            Func func = nullptr;
            {
                std::lock_guard<std::mutex> g(mtx);
                if (tasks.empty()) {
                    pending_count.store(0, std::memory_order_release);
                    return;
                }
                // Pop one task at a time before invoking it so both exception
                // unwinds and re-entrant flush() calls preserve strict FIFO
                // order and keep pending_count == tasks.size().
                func = tasks.front();
                tasks.pop_front();
                pending_count.store(tasks.size(), std::memory_order_release);
            }
            RematerializationCallbackScope scope;
            func();
        }
    }

    inline void push(Func func) {
        {
            std::lock_guard<std::mutex> g(mtx);
            tasks.push_back(func);
            pending_count.store(tasks.size(), std::memory_order_release);
        }
    }
};

EXTERN_LIB EventQueue event_queue;

#endif

} // jittor
