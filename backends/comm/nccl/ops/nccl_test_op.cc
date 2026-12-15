// ***************************************************************
// Copyright (c) 2019 Dun Liang <randonlang@gmail.com>. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <vector>
#include "core/var.h"
#include "nccl_test_op.h"
#include "utils/str_utils.h"

#include "nccl_wrapper.h"


namespace jittor {

#ifndef JIT
NcclTestOp::NcclTestOp(string cmd) : cmd(cmd) {
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    output = create_output(1, ns_float32);
}

void NcclTestOp::jit_prepare(JK& jk) {
    jk << "«T:float32";
}

#else // JIT
#ifdef JIT_cuda

static void test_with_mpi() {
    int size = 32*1024*1024;
    int myRank = mpi_world_rank;
    int nRanks = mpi_world_size;
    int localRank = mpi_local_rank;

    float *sendbuff, *recvbuff;
    NcclStream s;
    checkNcclErrors(JT_NCCL_RUNTIME(Malloc)(&sendbuff, size * sizeof(float)));
    checkNcclErrors(JT_NCCL_RUNTIME(Malloc)(&recvbuff, size * sizeof(float)));
    checkNcclErrors(JT_NCCL_RUNTIME(StreamCreate)(&s));

    //communicating using NCCL
    checkNcclErrors(ncclAllReduce((const void*)sendbuff, (void*)recvbuff, size, ncclFloat, ncclSum,
        nccl_process_group_comm(), s));

    //completing NCCL operation by synchronizing on the CUDA stream
    checkNcclErrors(JT_NCCL_RUNTIME(StreamSynchronize)(s));

    //free device buffers
    checkNcclErrors(JT_NCCL_RUNTIME(Free)(sendbuff));
    checkNcclErrors(JT_NCCL_RUNTIME(Free)(recvbuff));
    checkNcclErrors(JT_NCCL_RUNTIME(StreamDestroy)(s));

    LOGi << "MPI rank" << myRank << "Success";
}

void NcclTestOp::jit_run() {
    // The output var lives in device memory, so storing through its pointer from
    // the host faults ("invalid permissions") rather than writing the value. Copy
    // it across instead -- the test reads this back to confirm the op ran.
    T sentinel = 123;
    checkNcclErrors(JT_NCCL_RUNTIME(Memcpy)(output->ptr<T>(), &sentinel, sizeof(T),
                               JT_NCCL_RUNTIME(MemcpyHostToDevice)));
    if (cmd == "test_with_mpi") {
        test_with_mpi();
        return;
    }

    
    //managing 4 devices
    int previous_device = 0;
    checkNcclErrors(JT_NCCL_RUNTIME(GetDevice)(&previous_device));
    int nDev;
    checkNcclErrors(JT_NCCL_RUNTIME(GetDeviceCount)(&nDev));
    nDev = std::min(nDev, 2);

    std::vector<ncclComm_t> comms(nDev);
    int size = 32*1024*1024;
    int devs[4] = { 0, 1, 2, 3 };


    //allocating and initializing device buffers
    std::vector<float*> sendbuff(nDev, nullptr);
    std::vector<float*> recvbuff(nDev, nullptr);
    std::vector<NcclStream> s(nDev);


    for (int i = 0; i < nDev; ++i) {
        checkNcclErrors(JT_NCCL_RUNTIME(SetDevice)(i));
        checkNcclErrors(JT_NCCL_RUNTIME(Malloc)(&sendbuff[i], size * sizeof(float)));
        checkNcclErrors(JT_NCCL_RUNTIME(Malloc)(&recvbuff[i], size * sizeof(float)));
        checkNcclErrors(JT_NCCL_RUNTIME(Memset)(sendbuff[i], 1, size * sizeof(float)));
        checkNcclErrors(JT_NCCL_RUNTIME(Memset)(recvbuff[i], 0, size * sizeof(float)));
        checkNcclErrors(JT_NCCL_RUNTIME(StreamCreate)(&s[i]));
    }


    //initializing NCCL
    checkNcclErrors(ncclCommInitAll(comms.data(), nDev, devs));


    //calling NCCL communication API. Group API is required when using
    //multiple devices per thread
    checkNcclErrors(ncclGroupStart());
    for (int i = 0; i < nDev; ++i)
        checkNcclErrors(ncclAllReduce((const void*)sendbuff[i], (void*)recvbuff[i], size, ncclFloat, ncclSum,
    comms[i], s[i]));
    checkNcclErrors(ncclGroupEnd());


    //synchronizing on CUDA streams to wait for completion of NCCL operation
    for (int i = 0; i < nDev; ++i) {
        checkNcclErrors(JT_NCCL_RUNTIME(SetDevice)(i));
        checkNcclErrors(JT_NCCL_RUNTIME(StreamSynchronize)(s[i]));
    }


    //free device buffers and streams
    for (int i = 0; i < nDev; ++i) {
        checkNcclErrors(JT_NCCL_RUNTIME(SetDevice)(i));
        checkNcclErrors(JT_NCCL_RUNTIME(Free)(sendbuff[i]));
        checkNcclErrors(JT_NCCL_RUNTIME(Free)(recvbuff[i]));
        checkNcclErrors(JT_NCCL_RUNTIME(StreamDestroy)(s[i]));
    }


    //finalizing NCCL
    for (int i = 0; i < nDev; ++i)
        ncclCommDestroy(comms[i]);
    checkNcclErrors(JT_NCCL_RUNTIME(SetDevice)(previous_device));
}

#endif
#endif // JIT

} // jittor
