#include <acl/acl.h>
#include "acl_jittor.h"
#include "aclnn/aclnn.h"
#include "linalg_op_acl.h"

namespace jittor
{
    QrOpRunner::QrOpRunner() : BaseOpRunner("Qr")
    {
    }

    void QrOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        ret = aclnnQrGetWorkspaceSize(
            inputTensors[0], true, outputTensors[0], outputTensors[1],
            &workspaceSize, &executor);
        launch(ret, aclnnQr, true);
    }

    SvdOpRunner::SvdOpRunner() : BaseOpRunner("Svd")
    {
    }

    void SvdOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // outputTensors order: [0]=u, [1]=sigma, [2]=v.
        // aclnnSvdGetWorkspaceSize order: (input, fullMatrices, computeUV, sigma, u, v, ...).
        ret = aclnnSvdGetWorkspaceSize(
            inputTensors[0], false, true,
            outputTensors[1], outputTensors[0], outputTensors[2],
            &workspaceSize, &executor);
        launch(ret, aclnnSvd, true);
    }
}
