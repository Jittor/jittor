"""Native-shared error transport: failure objects stay failures, including custom types."""
import uuid
import pytest
import torch


class OperatorFailure(Exception):
    pass


@pytest.mark.parametrize('exception_type', [OperatorFailure, RuntimeError, MemoryError])
@pytest.mark.parametrize('raise_exception', [False, True])
def test_original_failure_object_is_returned_or_chained(exception_type, raise_exception):
    failure = exception_type('actual operator failure')
    library = torch.library.Library('opcheck_error_' + uuid.uuid4().hex, 'DEF')
    library.define('f(Tensor x) -> Tensor')
    def kernel(x):
        raise failure
    library.impl('f', kernel, 'CPU')
    op = getattr(torch.ops, library.ns).f.default
    sample = torch.ones(2, device='cpu')
    if raise_exception:
        with pytest.raises(Exception, match='test_schema') as caught:
            torch.library.opcheck(op, (sample,), test_utils='test_schema')
        assert caught.value.__cause__ is failure
    else:
        actual = torch.library.opcheck(op, (sample,), test_utils='test_schema', raise_exception=False)
        assert actual == {'test_schema': failure}
        assert actual['test_schema'] is failure
    torch.testing.assert_close(sample, torch.ones(2, device='cpu'), atol=0, rtol=0)


@pytest.mark.parametrize('exception_type', [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize('raise_exception', [False, True])
def test_process_control_is_never_converted_to_a_check_result(exception_type, raise_exception):
    failure = exception_type('control signal')
    library = torch.library.Library('opcheck_control_' + uuid.uuid4().hex, 'DEF')
    library.define('f(Tensor x) -> Tensor')
    def kernel(x):
        raise failure
    library.impl('f', kernel, 'CPU')
    op = getattr(torch.ops, library.ns).f.default
    with pytest.raises(exception_type) as caught:
        torch.library.opcheck(op, (torch.ones(2, device='cpu'),), test_utils='test_schema', raise_exception=raise_exception)
    assert caught.value is failure
