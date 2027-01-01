"""Public distribution contracts and CPU reference values from PyTorch 2.11."""
import math

import numpy as np
import pytest
import torch
from torch import distributions as d
from torch.distributions import constraints as c, transforms as tr
from torch.distributions.relaxed_bernoulli import LogitRelaxedBernoulli
from torch.distributions.relaxed_categorical import ExpRelaxedCategorical


def _close(result, expected, *, rtol=2e-6, atol=1e-6):
    assert isinstance(result, torch.Tensor)
    np.testing.assert_allclose(result.detach().cpu().numpy(), expected, rtol=rtol, atol=atol,
                               equal_nan=True)


def _normal():
    return d.Normal(torch.tensor([0., 1.]), torch.tensor([1., .5]))


def _no_moments(dist):
    for name in ("mean", "variance", "stddev"):
        with pytest.raises(NotImplementedError):
            getattr(dist, name)


def test_lower_cholesky_is_not_a_bijection():
    x = torch.tensor([[.5, 1.], [-.3, .2]])
    f = d.transform_to(c.lower_cholesky)
    assert isinstance(f, tr.LowerCholeskyTransform) and not f.bijective
    assert isinstance(f.domain, c.independent) and f.domain.base_constraint is c.real
    assert f.codomain is c.lower_cholesky and f.event_dim == 2
    _close(f(x), [[math.exp(.5), 0], [-.3, math.exp(.2)]])
    assert f.codomain.check(f(x)).item()
    assert not f.codomain.check(x).item()
    assert not f.codomain.check(torch.zeros(2, 2)).item()
    for value in (x, torch.stack([x, -x])):
        with pytest.raises(NotImplementedError):
            f.log_abs_det_jacobian(value, f(value))
    with pytest.raises(NotImplementedError):
        d.TransformedDistribution(d.Normal(x, torch.ones_like(x)), f).log_prob(f(x))
    with pytest.raises(NotImplementedError):
        d.biject_to(c.lower_cholesky)
    chain = tr.ComposeTransform([tr.ExpTransform(), f])
    assert not chain.bijective and chain.event_dim == 2
    for transform in (f, chain, tr.AbsTransform(), tr.CorrCholeskyTransform()):
        with pytest.raises(NotImplementedError):
            _ = transform.sign


def test_transform_metadata_and_tensor_jacobians():
    for f in (tr.ExpTransform(), tr.TanhTransform(), tr.AbsTransform(), tr.SigmoidTransform()):
        assert isinstance(f.domain, c.Constraint) and f.domain is c.real
        assert isinstance(f.codomain, c.Constraint) and f.event_dim == 0
    assert tr.ExpTransform().codomain is tr.AbsTransform().codomain is c.positive
    assert c.positive.lower_bound == 0
    for f, lo in ((tr.SigmoidTransform(), 0), (tr.TanhTransform(), -1)):
        assert (f.codomain.lower_bound, f.codomain.upper_bound) == (lo, 1)
        assert f.sign == f.inv.sign == 1
    _close(tr.AffineTransform(torch.tensor([1., -1.]), torch.tensor([2., .5])).sign, [1., 1.])
    _close(tr.PowerTransform(torch.tensor([2., -.5])).sign, [1., -1.])
    identity = tr.identity_transform
    assert isinstance(identity, tr.ComposeTransform) and not identity.parts
    assert identity.sign == 1 and identity.event_dim == 0
    vector = tr.AffineTransform(0, 2, event_dim=1)
    assert vector.event_dim == vector.domain.event_dim == vector.codomain.event_dim == 1
    affine = tr.AffineTransform(2., 3.)
    chain = tr.ComposeTransform([tr.ExpTransform(), affine])
    for f, x, expected in (
        (affine, torch.tensor([.3, .6]), [math.log(3)] * 2),
        (vector, torch.ones(2, 3), [3 * math.log(2)] * 2),
        (identity, torch.tensor([-1., 0., 2.]), [0.] * 3),
        (chain, torch.tensor([-1., 0., 1., 2.]), np.arange(-1, 3) + math.log(3)),
    ):
        assert isinstance(f(x), torch.Tensor)
        _close(f.log_abs_det_jacobian(x, f(x)), expected)


def test_registry_factories_and_constraint_checks():
    for registry in (d.transform_to, d.biject_to):
        assert registry(c.real) is tr.identity_transform
        assert isinstance(registry(c.unit_interval), tr.SigmoidTransform)
        assert isinstance(registry(c.real_vector), tr.IndependentTransform)
        for constraint, first in ((c.positive, tr.ExpTransform), (c.interval(-1, 2), tr.SigmoidTransform)):
            transform = registry(constraint)
            assert isinstance(transform, tr.ComposeTransform)
            assert [type(t) for t in transform.parts] == [first, tr.AffineTransform]
        with pytest.raises(NotImplementedError):
            registry(c.boolean)
    x = torch.tensor([.2, -.3, .5])
    softmax = d.transform_to(c.simplex)
    assert isinstance(softmax, tr.SoftmaxTransform) and not softmax.bijective
    _close(softmax(x), torch.softmax(x, -1).tolist())
    stick = d.biject_to(c.simplex)
    assert isinstance(stick, tr.StickBreakingTransform) and stick.bijective
    y = stick(x)
    assert stick.forward_shape((2, 3)) == (2, 4) and stick.inverse_shape((2, 4)) == (2, 3)
    _close(y, [.28933576, .19208607, .32279387, .19578436])
    _close(stick.inv(y), x.tolist())
    _close(stick.log_abs_det_jacobian(x, y), -5.651462)
    assert c.simplex.check(y).item()
    assert c.simplex.check(torch.tensor([[0., 1.], [-1., 2.], [.3, .3]])).tolist() == [True, False, False]
    pd = d.transform_to(c.positive_definite)
    assert isinstance(pd, tr.PositiveDefiniteTransform) and not pd.bijective
    matrix = torch.tensor([[0., 0.], [.5, 0.]])
    _close(pd(matrix), [[1., .5], [.5, 1.25]])
    _close(pd.inv(pd(matrix)), matrix.tolist())
    assert c.positive_definite.check(pd(matrix)).item()
    assert not c.positive_definite.check(-torch.eye(2)).item()
    with pytest.raises(NotImplementedError):
        d.biject_to(c.positive_definite)


def test_composite_constraint_registries():
    x = torch.tensor([[0., 1., 2.], [-1., 0., 1.]])
    cat = c.cat([c.positive, c.unit_interval], dim=-1, lengths=[2, 1])
    stack = c.stack([c.real, c.positive], dim=0)
    for registry in (d.transform_to, d.biject_to):
        for constraint, cls, jacobian in (
            (cat, tr.CatTransform, [[0., 1., -2.2538562], [-1., 0., -1.6265233]]),
            (stack, tr.StackTransform, [[0., 0., 0.], [-1., 0., 1.]]),
        ):
            transform = registry(constraint)
            assert isinstance(transform, cls) and transform.bijective
            y = transform(x)
            assert constraint.check(y).all().item()
            _close(transform.inv(y), x.tolist())
            _close(transform.log_abs_det_jacobian(x, y), jacobian)
        with pytest.raises(NotImplementedError):
            registry(c.integer_interval(0, 1))
    registry = d.constraint_registry.ConstraintRegistry()
    registry.register(c.positive, lambda constraint: tr.ExpTransform())
    assert isinstance(registry(c.greater_than(1)), tr.ExpTransform)
    with pytest.raises(TypeError):
        registry(object(), lambda constraint: tr.ExpTransform())


def test_sigmoid_tanh_boundaries_and_densities():
    sg, th = tr.SigmoidTransform(), tr.TanhTransform()
    x = torch.tensor([-100., -30., -20., 0., 20., 30., 100.])
    expected = [torch.finfo(torch.float32).tiny, 9.35762359e-14, 2.06115369e-9, .5] + [1 - 2**-23] * 3
    for f in (sg, tr._clipped_sigmoid, d.biject_to(c.unit_interval), d.transform_to(c.unit_interval)):
        _close(f(x), expected, atol=0, rtol=1.2e-7)
    _close(sg.inv(torch.tensor([0., 1e-38, 1e-30, 1e-20, 1e-8, 1e-7, .5, 1 - 1e-8, 1.])),
           [-87.33655, -87.33655, -69.07755, -46.0517, -18.42068, -16.1181, 0., 15.94238, 15.94238])
    _close(sg.inv(torch.tensor([0., 1e-38, 1e-30, 1e-20, .5, 1 - 1e-16], dtype=torch.float64)),
           [math.log(np.finfo(np.float64).tiny), -87.49823353377374, -69.07755278982137,
            -46.051701859880914, 0., 36.04365338911715], atol=1e-12, rtol=1e-12)
    _close(th.inv(torch.tensor([-1.5, -1., -.99999994, 0., .99999994, 1., 1.5])),
           [np.nan, -np.inf, -8.66434, 0., 8.66434, np.inf, np.nan])
    _close(th._inverse(torch.tensor([-1.5, -1., 2., .5])), [np.nan, -np.inf, np.nan, .5493062])
    _close(d.TransformedDistribution(_normal(), sg).log_prob(torch.tensor([1e-9, 1e-20])),
           [-194.92256, -4381.899])
    _close(d.TransformedDistribution(_normal(), th).log_prob(torch.tensor([1., -1.])), [np.nan, np.nan])


def test_transformed_cdf_inverse_and_moments():
    q = torch.tensor([.25, .75])
    for transforms, x, cdf, icdf in (
        ([tr.ExpTransform()], [.5, 1.], [.2441086, .02275014], [.5094163, 3.808536]),
        ([tr.SigmoidTransform()], [.25, .75], [.1359686, .5781741], [.3374923, .7920365]),
        ([tr.AffineTransform(2., -3.)], [-1., 2.5], [.1586553, .9901847], [-.02346921, .0117346]),
        ([tr.ExpTransform(), tr.AffineTransform(2., 3.)], [3.5, 4.], [.2441086, .002469927],
         [3.528249, 13.425608]),
    ):
        dist = d.TransformedDistribution(_normal(), transforms)
        _no_moments(dist)
        assert dist.has_rsample
        _close(dist.cdf(torch.tensor(x)), cdf)
        _close(dist.icdf(q), icdf)
        _close(dist.cdf(dist.icdf(q)), q.tolist())


def test_transformed_expand_and_separate_validation():
    base = _normal()
    assert d.TransformedDistribution(base, []).support is base.support
    f = tr.ExpTransform()
    for validate in (None, True):
        dist = d.TransformedDistribution(base, f, validate_args=validate)
        assert dist.support is c.positive
        with pytest.raises(ValueError):
            dist.log_prob(torch.tensor([0., 1.]))
        expanded = dist.expand((3, 2))
        assert expanded.batch_shape == (3, 2) and expanded.event_shape == ()
        assert expanded.transforms is dist.transforms
        _close(expanded.log_prob(torch.tensor([[.5, 1.]] * 3)), [[-.4660178, -2.225791]] * 3)
        with pytest.raises(ValueError):
            expanded.log_prob(torch.zeros(3, 2))
    off = d.TransformedDistribution(base, f, validate_args=False)
    _close(off.log_prob(torch.tensor([0., 1.])), [np.nan, -2.225791])
    with pytest.raises(ValueError):
        off.log_prob(torch.tensor([-1., 1.]))
    unchecked = d.TransformedDistribution(d.Normal(0., 1., validate_args=False), f, validate_args=False)
    assert math.isnan(unchecked.log_prob(torch.tensor(-1.)).item())


def test_transformed_event_shapes_and_jacobian_reduction():
    normal = d.Normal(torch.tensor([[.5, 1.], [-.3, .2]]), torch.ones(2, 2))
    affine = tr.AffineTransform(torch.tensor([[.5, -.5], [1., 2.]]),
                                torch.tensor([[2., .5], [1.5, 3.]]), event_dim=2)
    dist = d.TransformedDistribution(normal, affine)
    assert isinstance(dist.base_dist, d.Independent)
    assert dist.base_dist.batch_shape == () and dist.base_dist.event_shape == (2, 2)
    _close(dist.log_prob(affine(torch.tensor([[.1, .2], [-.3, .4]]))), -5.599832)
    corr = d.biject_to(c.corr_cholesky)
    assert corr.domain.event_dim == 1 and corr.codomain.event_dim == 2
    with pytest.raises(ValueError):
        _ = corr.event_dim
    x = torch.tensor([.2, -.3, .5])
    y = corr(x)
    _close(y, [[1., 0., 0.], [.1973753, .980328, 0.], [-.2913126, .4420742, .8483557]])
    _close(corr.log_abs_det_jacobian(x, y), -.4129875)
    dist = d.TransformedDistribution(d.Normal(torch.zeros(3), torch.ones(3)), corr)
    assert isinstance(dist.base_dist, d.Independent)
    assert dist.base_dist.batch_shape == () and dist.base_dist.event_shape == (3,)
    assert dist.support is c.corr_cholesky
    _close(dist.log_prob(y), -2.533828)
    expanded = dist.expand((4,))
    assert expanded.event_shape == (3, 3) and expanded.base_dist.batch_shape == (4,)
    _close(expanded.log_prob(y), [-2.533828] * 4)


def test_independent_support_enumeration_and_expansion():
    normal = d.Normal(torch.zeros(2, 3), torch.ones(2, 3))
    ind = d.Independent(normal, 1)
    assert ind.has_rsample and not ind.has_enumerate_support
    assert isinstance(ind.support, c.independent) and ind.support.base_constraint is c.real
    assert ind.support.event_dim == 1
    assert ind.support.check(torch.tensor([[0., math.inf, 1.], [0., math.nan, 1.]])).tolist() == [True, False]
    for op in (ind.cdf, ind.icdf):
        with pytest.raises(NotImplementedError):
            op(normal.mean)
    with pytest.raises(NotImplementedError, match="cartesian product"):
        ind.enumerate_support()
    expanded = ind.expand((4, 2))
    assert expanded.batch_shape == (4, 2) and expanded.event_shape == (3,)
    assert expanded.has_rsample and expanded.rsample((5,)).shape == (5, 4, 2, 3)
    for matrix in (d.Independent(ind, 1), d.Independent(normal, 2)):
        assert matrix.has_rsample and matrix.support.event_dim == 2
        assert matrix.support.check(normal.mean).item()
    bern = d.Bernoulli(torch.tensor([.2, .8]))
    scalar = d.Independent(bern, 0)
    assert scalar.has_enumerate_support and not scalar.has_rsample
    assert scalar.support is c.boolean and scalar.support.is_discrete
    _close(scalar.enumerate_support(), [[0., 0.], [1., 1.]])
    _close(scalar.enumerate_support(expand=False), [[0.], [1.]])
    vector = d.Independent(bern, 1)
    assert not vector.has_enumerate_support and vector.support.is_discrete
    assert not vector.support.check(torch.tensor([.5, 1.])).item()
    with pytest.raises(NotImplementedError, match="cartesian product"):
        vector.enumerate_support()
    categorical = d.Independent(d.Categorical(torch.ones(2, 2)), 0)
    assert categorical.support.is_discrete
    _close(categorical.enumerate_support(), [[0, 0], [1, 1]])
    geo = d.Independent(d.Geometric(probs=torch.tensor([.2, .8])), 1).expand((3,))
    assert geo.batch_shape == (3,) and geo.event_shape == (2,)
    _close(geo.log_prob(torch.tensor([1., 2.])), [-5.274601] * 3)


def test_mixture_same_family_support_validation_and_expand():
    mix = d.Categorical(torch.tensor([[.3, .7], [.6, .4]]))
    comp = d.Normal(torch.tensor([[0., 1.], [2., 3.]]), torch.tensor([[.5, 1.], [1.5, 2.]]))
    msf = d.MixtureSameFamily(mix, comp)
    assert isinstance(msf.support, c.MixtureSameFamilyConstraint)
    assert msf.support.base_constraint is c.real and msf.support.event_dim == 0
    assert msf.support.check(torch.tensor([.5, math.nan])).tolist() == [True, False]
    assert not msf.has_rsample
    expanded = msf.expand((5, 2))
    assert isinstance(expanded, d.MixtureSameFamily)
    assert expanded.batch_shape == expanded.mixture_distribution.batch_shape == (5, 2)
    assert expanded.component_distribution.batch_shape == (5, 2, 2)
    _close(expanded.log_prob(torch.tensor([[.5, -.5]] * 5)), [[-.9374425, -2.863892]] * 5)
    assert expanded.sample((3,)).shape == (3, 5, 2)
    for bad in (torch.tensor([.2, .3, .5]), torch.ones(3, 2)):
        with pytest.raises(ValueError):
            d.MixtureSameFamily(d.Categorical(bad), comp, validate_args=False)
    vector = d.MixtureSameFamily(d.Categorical(torch.tensor([.3, .7])), d.Independent(comp, 1))
    assert vector.support.event_dim == 1 and isinstance(vector.support.base_constraint, c.independent)
    assert vector.support.check(torch.tensor([.5, -.5])).item()
    with pytest.raises(NotImplementedError):
        vector.cdf(torch.tensor([.5, -.5]))


def test_relaxed_bernoulli_logit_base_and_boundary_density():
    probs = torch.tensor([.3, .7])
    temp = torch.tensor([.5, 1.])
    dist = d.RelaxedBernoulli(temp, probs=probs, validate_args=False)
    assert isinstance(dist, d.TransformedDistribution) and not isinstance(dist, d.Bernoulli)
    assert isinstance(dist.base_dist, LogitRelaxedBernoulli)
    assert dist.has_rsample and not dist.base_dist.has_rsample
    assert dist.support is c.unit_interval and dist.base_dist.support is c.real
    assert dist.arg_constraints == dist.base_dist.arg_constraints == {"probs": c.unit_interval, "logits": c.real}
    _no_moments(dist)
    for x, expected in (
        (0., [43.822426, -.84729767]), (.25, [-.42758322, -.53899646]),
        (1., [6.43045235, .84729671]), (-.1, [43.822426, -.84729767]),
        (1.1, [6.43045235, .84729671]), (1e-8, [9.364023, -.84729767]),
        (math.inf, [6.43045235, .84729671]),
    ):
        _close(dist.log_prob(torch.tensor(x)), expected)
    checked = d.RelaxedBernoulli(torch.tensor(.5), probs=probs)
    _close(checked.base_dist.log_prob(torch.tensor([-1., 2.])), [-2.109445, -2.085265])
    expanded = checked.expand((3, 2))
    assert expanded.batch_shape == (3, 2) and expanded.temperature is checked.temperature
    _close(expanded.log_prob(torch.tensor([[.25, .75]] * 3)), [[-.42758322] * 2] * 3)
    with pytest.raises(ValueError):
        expanded.log_prob(torch.tensor(1.1))
    with pytest.raises(ValueError):
        d.RelaxedBernoulli(temp, probs=torch.tensor([.3, 1.2]))


def test_relaxed_one_hot_simplex_and_log_boundary():
    probs = torch.tensor([[.2, .3, .5], [.1, .6, .3]])
    temp = torch.tensor([[.5], [1.]])
    dist = d.RelaxedOneHotCategorical(temp, probs=probs, validate_args=False)
    assert isinstance(dist, d.TransformedDistribution) and not isinstance(dist, d.OneHotCategorical)
    assert isinstance(dist.base_dist, ExpRelaxedCategorical) and dist.has_rsample
    assert dist.support is c.simplex
    assert dist.arg_constraints == {"probs": c.simplex, "logits": c.real_vector}
    _no_moments(dist)
    # The (2, 1) temperature broadcasts with the reduced (2,) event scores.
    interior = torch.tensor([[.3, .3, .4], [.2, .5, .3]])
    _close(dist.log_prob(interior), [[-.81130028, -.67717028], [.57499409, .70912409]],
           rtol=1.2e-7, atol=0)
    zero = torch.tensor([[0., .5, .5], [0., .5, .5]])
    negative = torch.tensor([[-.1, .6, .5], [0., .5, .5]])
    for y in (zero, negative):
        _close(dist.log_prob(y), np.full((2, 2), np.nan))
    expanded = dist.expand((3, 2))
    assert expanded.batch_shape == (3, 2) and expanded.event_shape == (3,)
    assert expanded.temperature is dist.temperature
    assert expanded.rsample((4,)).shape == (4, 3, 2, 3)
    checked = d.RelaxedOneHotCategorical(temp, probs=probs)
    for invalid in (negative, torch.ones_like(probs)):
        with pytest.raises(ValueError):
            checked.log_prob(invalid)


def test_mixture_density_keeps_only_input_gradients():
    mix = d.Categorical(torch.tensor([.3, .7]))
    loc = torch.tensor([-1., 2.])
    x = torch.tensor([.5])
    fixed = d.MixtureSameFamily(mix, d.Normal(loc, torch.ones_like(loc)))
    assert not fixed.log_prob(x).requires_grad
    centers = loc.clone().requires_grad_(True)
    trainable = d.MixtureSameFamily(mix, d.Normal(centers, torch.ones_like(centers)))
    trainable.log_prob(x).sum().backward()
    _close(centers.grad, [.45, -1.05])
