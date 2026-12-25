"""Global module replays retire before runtime cleanup, without another execution."""
import textwrap

import jittor as jt
import pytest
import torch
from _helpers.child_process import run_child_script


def _probe_script(device, exit_kind='success', explicit=False, conv=False):
    setup = f'device={device!r}\nexit_kind={exit_kind!r}\nexplicit={explicit!r}\nconv={conv!r}\n'
    return setup + textwrap.dedent('''
        import sys
        import numpy as np
        import jittor as jt
        from jittor.compat.shim import activate
        activate()
        import torch

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if conv:
                    self.conv = torch.nn.Conv3d(8,16,(1,2,2),stride=(1,2,2),bias=False).to(
                        dtype=torch.bfloat16, device=device)
            def forward(self, x):
                return self.conv(x) if conv else (x + 2) * 3

        with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, auto_flush_ops=0, backend_fallback='error'):
            before=jt.core.backend_fallback_count()
            module=Block().eval()
            if conv:
                raw=np.arange(1*8*3*8*8,dtype=np.float32).reshape(1,8,3,8,8)%5/8
                dtype=torch.bfloat16
            else:
                raw=np.arange(256,dtype=np.float32).reshape(16,16)/8
                dtype=torch.float32
            inputs=[torch.tensor(raw+i/8,device=device,dtype=dtype) for i in range(9)]
            eager=[module(x) for x in inputs]
            if conv:
                assert eager[0]._producer_name() == 'rocm_conv3d'
            references=[x.float().cpu().numpy().copy() for x in eager]
            model=torch.compile(module,mode='reduce-overhead')
            outputs=[model(x) for x in inputs[:8]]
            for out, expected in zip(outputs,references):
                assert out.device.type==device
                if device=='cuda':
                    assert jt.core.dispatch_context([out])[0]!='cpu'
                np.testing.assert_array_equal(out.float().cpu().numpy(),expected)
            replay=model._replay
            assert replay.refused is None and replay.stats['replayed']+replay.stats['graph']>=4
            if explicit:
                # These calls are ordinary lifetime management, not shutdown.
                replay.invalidate()
                replay.invalidate()
                assert replay._capture is None and not replay._cuda_graph
                again=model(inputs[8])
                np.testing.assert_array_equal(again.float().cpu().numpy(),references[8])
                assert replay._capture is not None and replay.refused is None
                for out, expected in zip(outputs,references):
                    np.testing.assert_array_equal(out.float().cpu().numpy(),expected)
            assert jt.core.backend_fallback_count()==before
            print('GLOBAL_REPLAY_READY',flush=True)
        # Make the unread node after all scope transitions (changing use_cuda
        # itself can synchronize). A CPU input does not switch the accelerator
        # used by the still-live replay. There is no later read.
        jt.flags.auto_flush_ops=0
        cpu_input=torch.zeros((1,),device='cpu')
        unused=jt.code((1,), 'float32', [cpu_input], cpu_src=r\"\"\"
            printf("UNRELATED_LAZY_EXECUTED\\n"); fflush(stdout); @out(0)=1;
        \"\"\")
        assert not unused.is_finished

        # Observe only after the real calls and output checks above. This
        # catches the former finalizing invalidate()->jt.sync path even on
        # a CPU build where it happened not to corrupt a native plan.
        sync=jt.sync
        wait=jt.core._wait_for_devices
        cleanup=jt.core.cleanup
        write=__import__('os').write
        def watched_sync(*args, **kwargs):
            write(2,b'UNEXPECTED_EXIT_SYNC\\n')
            return sync(*args, **kwargs)
        def watched_wait():
            write(2,b'EXIT_WAIT\\n')
            if exit_kind=='pending_error':
                # Inject the same wait failure handled by jittor_exit. Do
                # not manufacture an illegal device memory access here.
                raise RuntimeError('PENDING-DEVICE-FAILURE')
            return wait()
        def watched_cleanup():
            if exit_kind=='success' and replay._capture is None and not replay._cuda_graph:
                write(2,b'CAPTURE_RETIRED_BEFORE_CLEANUP\\n')
            write(2,b'EXIT_CLEANUP\\n')
            return cleanup()
        jt.sync=watched_sync
        jt.core._wait_for_devices=watched_wait
        jt.core.cleanup=watched_cleanup
        if exit_kind=='failure':
            sys.exit(23)
    ''')


def _run_probe(device, **options):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('accelerator required')
    result=run_child_script(_probe_script(device,**options),text=True,
                            name='global_compile_exit',crash_isolated=True)
    report=result.stdout+result.stderr
    assert 'GLOBAL_REPLAY_READY' in report,report
    assert 'UNEXPECTED_EXIT_SYNC' not in report,report
    assert 'UNRELATED_LAZY_EXECUTED\n' not in report,report
    return result,report


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('explicit',[False,True])
def test_global_compiled_module_retires_without_an_exit_execution(device,explicit):
    result,report=_run_probe(device,explicit=explicit)
    assert result.returncode==0,report
    assert 'EXIT_WAIT' in report and 'CAPTURE_RETIRED_BEFORE_CLEANUP' in report,report
    assert report.index('EXIT_WAIT')<report.index('CAPTURE_RETIRED_BEFORE_CLEANUP')<report.index('EXIT_CLEANUP'),report


@pytest.mark.skipif(not jt.compiler.has_rocm,reason='requires ROCm for MIOpen Conv3d replay')
def test_rocm_global_convolution_replay_exits_cleanly():
    result,report=_run_probe('cuda',conv=True)
    assert result.returncode==0,report
    assert 'CAPTURE_RETIRED_BEFORE_CLEANUP' in report,report


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('exit_kind,expected_code',[('failure',23),('pending_error',1)])
def test_global_compiled_module_error_exit_keeps_original_status(device,exit_kind,expected_code):
    result,report=_run_probe(device,exit_kind=exit_kind)
    assert result.returncode==expected_code,report
    assert 'CAPTURE_RETIRED_BEFORE_CLEANUP' not in report,report
    if exit_kind=='failure':
        assert 'EXIT_WAIT' not in report and 'EXIT_CLEANUP' in report,report
    else:
        assert 'EXIT_WAIT' in report and 'EXIT_CLEANUP' not in report,report
        assert 'a device error was still pending' in result.stderr,result.stderr
        assert 'PENDING-DEVICE-FAILURE' in result.stderr,result.stderr
