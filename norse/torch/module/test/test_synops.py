import pytest
import torch
from torch import nn

from norse.torch.module.lif import LIFCell
from norse.torch.functional.synops import (
    linear_synops_accumulator,
    conv_synops_accumulator,
    synops_accumulator,
)
from norse.torch.module.synops import SynOpsCounter


def test_linear_synops_accumulator_counts_correctly():
    # 2 spikes, fan-out of 8 → 16 synops
    spikes = torch.tensor([[1.0, 0.0, 1.0, 0.0]])  # 1 batch, 4 inputs, 2 spikes
    layer = nn.Linear(4, 8)
    result = linear_synops_accumulator(spikes, layer)
    assert result == 16


def test_linear_synops_accumulator_accumulates_state():
    spikes = torch.ones(1, 4)  # 4 spikes
    layer = nn.Linear(4, 8)
    state = linear_synops_accumulator(spikes, layer, state=10)
    assert state == 10 + 4 * 8  # 10 + 32 = 42


def test_linear_synops_accumulator_none_state():
    spikes = torch.zeros(2, 3)  # no spikes
    layer = nn.Linear(3, 5)
    result = linear_synops_accumulator(spikes, layer)
    assert result == 0


def _brute_force_conv_synops(spikes, layer):
    # Reference count, independent of the implementation: for every output
    # position and output channel, count the spiking inputs inside its
    # receptive field (zero padding only).
    _, in_channels, height, width = spikes.shape
    kernel_h, kernel_w = layer.kernel_size
    stride_h, stride_w = layer.stride
    pad_h, pad_w = layer.padding
    dil_h, dil_w = layer.dilation
    in_per_group = in_channels // layer.groups
    out_per_group = layer.out_channels // layer.groups
    out_h = (height + 2 * pad_h - dil_h * (kernel_h - 1) - 1) // stride_h + 1
    out_w = (width + 2 * pad_w - dil_w * (kernel_w - 1) - 1) // stride_w + 1
    total = 0
    for batch in range(spikes.shape[0]):
        for out_channel in range(layer.out_channels):
            group = out_channel // out_per_group
            for in_channel in range(group * in_per_group, (group + 1) * in_per_group):
                for oy in range(out_h):
                    for ox in range(out_w):
                        for ky in range(kernel_h):
                            for kx in range(kernel_w):
                                y = oy * stride_h - pad_h + ky * dil_h
                                x = ox * stride_w - pad_w + kx * dil_w
                                if 0 <= y < height and 0 <= x < width:
                                    total += int(spikes[batch, in_channel, y, x])
    return total


def test_conv_synops_accumulator_counts_correctly():
    # A spike in the corner of a 4x4 input only lies in the receptive field of
    # one output position of a 3x3 kernel (no padding), so it triggers one MAC
    # per output channel: 4, not 4 * 3 * 3.
    spikes = torch.zeros(1, 2, 4, 4)
    spikes[0, 0, 0, 0] = 1.0  # 1 spike
    layer = nn.Conv2d(2, 4, kernel_size=3)
    result = conv_synops_accumulator(spikes, layer)
    assert result == 4


def test_conv_synops_accumulator_grouped():
    # groups=2 halves the synops compared with groups=1
    spikes = torch.ones(1, 4, 4, 4)  # 64 spikes, 4 channels
    layer = nn.Conv2d(4, 8, kernel_size=3, groups=2)
    result = conv_synops_accumulator(spikes, layer)
    # 2x2 output positions, 8 output channels, 2 input channels * 3 * 3 inputs each
    assert result == 2 * 2 * 8 * (2 * 3 * 3)
    ungrouped = conv_synops_accumulator(spikes, nn.Conv2d(4, 8, kernel_size=3))
    assert result * 2 == ungrouped


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"stride": 2},
        {"padding": 1},
        {"stride": 2, "padding": 1},
        {"groups": 2},
        {"dilation": 2},
        {"stride": (2, 1), "padding": (1, 0), "dilation": (1, 2)},
    ],
)
def test_conv_synops_accumulator_matches_brute_force(kwargs):
    torch.manual_seed(0)
    spikes = (torch.rand(2, 4, 7, 7) < 0.3).float()
    layer = nn.Conv2d(4, 6, kernel_size=3, **kwargs)
    result = conv_synops_accumulator(spikes, layer)
    assert result == _brute_force_conv_synops(spikes, layer)


def test_conv_synops_accumulator_non_zero_padding_mode():
    # With circular padding, a corner spike is also read through the wrapped
    # border: it reaches 3x3 output positions, against 2x2 with zero padding.
    spikes = torch.zeros(1, 1, 4, 4)
    spikes[0, 0, 0, 0] = 1.0
    circular = nn.Conv2d(1, 2, kernel_size=3, padding=1, padding_mode="circular")
    zeros = nn.Conv2d(1, 2, kernel_size=3, padding=1)
    assert conv_synops_accumulator(spikes, circular) == 2 * 3 * 3
    assert conv_synops_accumulator(spikes, zeros) == 2 * 2 * 2


def test_conv_synops_accumulator_non_float_spikes():
    spikes = torch.zeros(1, 2, 4, 4, dtype=torch.bool)
    spikes[0, 0, 0, 0] = True
    layer = nn.Conv2d(2, 4, kernel_size=3)
    assert conv_synops_accumulator(spikes, layer) == 4


def test_synops_accumulator_dispatches_linear():
    spikes = torch.ones(1, 4)
    layer = nn.Linear(4, 6)
    result = synops_accumulator(spikes, layer)
    assert result == 4 * 6


def test_synops_accumulator_dispatches_conv():
    spikes = torch.ones(1, 2, 3, 3)  # 18 spikes
    layer = nn.Conv2d(2, 4, kernel_size=3)
    result = synops_accumulator(spikes, layer)
    # A single output position sees all 18 spikes, for each of the 4 channels
    assert result == 18 * 4


def test_synops_accumulator_rejects_unsupported_layer():
    spikes = torch.ones(1, 4)
    with pytest.raises(TypeError):
        synops_accumulator(spikes, nn.ReLU())


def test_synops_counter_module_linear():
    cell = LIFCell()
    counter = SynOpsCounter(nn.Linear(2, 8))
    data = torch.ones(5, 2) + 10  # drives all neurons to fire
    z, _ = cell(data)
    z_out, count = counter(z)
    assert z_out.shape == z.shape
    assert count == z.sum().item() * 8


def test_synops_counter_module_accumulates():
    cell = LIFCell()
    counter = SynOpsCounter(nn.Linear(2, 8))
    data = torch.ones(5, 2) + 10

    z1, s = cell(data)
    _, count1 = counter(z1)

    z2, s = cell(data, s)
    _, count2 = counter(z2)

    assert count2 == count1 + z2.sum().item() * 8
    assert counter.state == count2


def test_synops_counter_module_state_persists():
    layer = nn.Linear(3, 5)
    counter = SynOpsCounter(layer)
    spikes = torch.ones(2, 3)  # 6 spikes → 6*5=30 synops per step
    _, c1 = counter(spikes)
    _, c2 = counter(spikes)
    assert c1 == 30
    assert c2 == 60


def test_synops_counter_reset():
    layer = nn.Linear(3, 5)
    counter = SynOpsCounter(layer)
    spikes = torch.ones(2, 3)
    _, c1 = counter(spikes)
    assert c1 == 30
    counter.reset()
    assert counter.state is None
    _, c2 = counter(spikes)
    assert c2 == 30  # starts fresh after reset


def test_conv_synops_accumulator_is_differentiable():
    # As with the linear count, the conv count can be used in a loss term:
    # its gradient with respect to a spike is the number of operations it
    # triggers (here 4 output channels at one output position for the corner).
    spikes = torch.zeros(1, 2, 4, 4, requires_grad=True)
    layer = nn.Conv2d(2, 4, kernel_size=3)
    conv_synops_accumulator(spikes, layer).backward()
    assert spikes.grad[0, 0, 0, 0] == 4
    assert spikes.grad[0, 0, 1, 1] == 4 * 2 * 2
    linear_spikes = torch.zeros(1, 3, requires_grad=True)
    linear_synops_accumulator(linear_spikes, nn.Linear(3, 5)).backward()
    assert torch.all(linear_spikes.grad == 5)
