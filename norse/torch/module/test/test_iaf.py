import pytest
import torch

from norse.torch.functional.iaf import IAFFeedForwardState, IAFParameters
from norse.torch.module.iaf import IAFCell, IAF


def test_iaf_cell_feed_forward_step_batch():
    x = torch.ones(2, 1)
    s = IAFFeedForwardState(v=torch.zeros(2, 1))

    z, s = IAFCell()(x, s)
    assert z.shape == (2, 1)
    assert torch.all(torch.eq(s.v, x))


def test_iaf_cell_backward():
    x = torch.ones(2, 1)

    z, s = IAFCell()(x)
    z.sum().backward()
    assert s.v.grad_fn is not None


def test_iaf_feed_forward():
    x = torch.ones(10, 1)
    s = IAFFeedForwardState(v=torch.zeros(2, 1))

    z, s = IAF()(x)
    assert z.shape == (10, 1)
    assert s.v.shape == (1,)


@pytest.mark.parametrize("module, shape", [(IAFCell, (2, 4)), (IAF, (3, 2, 4))])
def test_iaf_does_not_mutate_parameters(module, shape):
    p = IAFParameters(v_reset=torch.as_tensor(0.0))
    z, _ = module(p)(torch.ones(*shape))
    z.sum().backward()
    assert not p.v_reset.requires_grad
    assert p.v_reset.grad is None


@pytest.mark.parametrize("module, shape", [(IAFCell, (2, 4)), (IAF, (3, 2, 4))])
@pytest.mark.parametrize("scale", [None, 1.0])
def test_iaf_gradient_reaches_v_reset(module, shape, scale):
    leaf = torch.zeros(1, requires_grad=True)
    v_reset = leaf if scale is None else leaf * scale  # leaf or computed tensor
    _, s = module(IAFParameters(v_reset=v_reset))(torch.full(shape, 0.01))
    s.v.sum().backward()
    assert leaf.grad.item() > 0
