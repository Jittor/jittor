#pragma once
#include "base_op.h"

namespace jittor {

class SvdOpRunner : public BaseOpRunner {
public:
    explicit SvdOpRunner(bool vectors = true) : BaseOpRunner("Svd"), vectors(vectors) {}

protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
    bool vectors;
};

class SvdValuesOpRunner : public SvdOpRunner {
public:
    SvdValuesOpRunner() : SvdOpRunner(false) {}
};

class LinalgQrOpRunner : public BaseOpRunner {
public:
    LinalgQrOpRunner() : BaseOpRunner("LinalgQr") {}

protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

class TriangularSolveOpRunner : public BaseOpRunner {
public:
    TriangularSolveOpRunner() : BaseOpRunner("TriangularSolve") {}

protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

class SlogdetOpRunner : public BaseOpRunner {
public:
    SlogdetOpRunner() : BaseOpRunner("Slogdet") {}

protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

}
