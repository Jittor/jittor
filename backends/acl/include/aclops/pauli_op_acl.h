#pragma once
#include <vector>
#include "core/var.h"

namespace jittor
{
    class PauliBaseOpRunner
    {
    public:
        std::vector<Var *> in_;
        std::vector<Var *> out_;
        string jt_name;

        void add(Var *var, bool is_input)
        {
            if (is_input) in_.push_back(var);
            else out_.push_back(var);
        }

        virtual ~PauliBaseOpRunner() = default;
        virtual void run() = 0;
    };

    class PauliProductOpRunner : public PauliBaseOpRunner
    {
    public:
        void run() override;
    };

    class PauliFixedExpectationOpRunner : public PauliBaseOpRunner
    {
    public:
        void run() override;
    };

    class PauliOverlapsOpRunner : public PauliBaseOpRunner
    {
    public:
        void run() override;
    };

    class PauliDMExpectationOpRunner : public PauliBaseOpRunner
    {
    public:
        void run() override;
    };

    class PauliDMScatterOpRunner : public PauliBaseOpRunner
    {
    public:
        void run() override;
    };
}
