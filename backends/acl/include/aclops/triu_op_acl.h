#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class TriuOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        TriuOpRunner();
    };

    class TrilOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        TrilOpRunner();
    };

    class DiagOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        DiagOpRunner();
    };

    class CumminOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        CumminOpRunner();
    };

    class CummaxOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        CummaxOpRunner();
    };

    class HistcOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        HistcOpRunner();
    };

    class Atan2OpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        Atan2OpRunner();
    };

    class LogAddExpOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        LogAddExpOpRunner();
    };

}
