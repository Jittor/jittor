#pragma once
#include "base_op.h"

namespace jittor {
struct SortOpRunner : public BaseOpRunner {
    SortOpRunner();
    SortOpRunner(bool stable, int64_t dim, bool descending);
    bool stable;
    int64_t dim;
    bool descending;
protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

struct ArgsortOpRunner : public BaseOpRunner {
    ArgsortOpRunner();
protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

struct KthvalueOpRunner : public BaseOpRunner {
    KthvalueOpRunner();
protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

struct MedianOpRunner : public BaseOpRunner {
    MedianOpRunner();
protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

struct MedianDimOpRunner : public BaseOpRunner {
    MedianDimOpRunner();
protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

struct SearchSortedOpRunner : public BaseOpRunner {
    SearchSortedOpRunner();
protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

struct Unique2OpRunner : public BaseOpRunner {
    Unique2OpRunner();
protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};
}
