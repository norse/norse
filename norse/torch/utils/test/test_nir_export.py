import torch
import nir
import numpy as np

import norse.torch as norse

import pytest


def test_conv2d():
    m = norse.SequentialState(torch.nn.Conv2d(1, 2, 3))
    # type_check=False because Conv2d is created without input_shape
    graph = norse.to_nir(m, type_check=False)
    assert len(graph.nodes) == 3
    assert isinstance(graph.nodes["input_tensor"], nir.Input)
    assert isinstance(graph.nodes["_0"], nir.Conv2d)
    assert isinstance(graph.nodes["output"], nir.Output)
    assert len(graph.edges) == 2


def test_conv1d():
    m = norse.SequentialState(torch.nn.Conv1d(1, 2, 3))
    # type_check=False because Conv1d is created without input_shape
    graph = norse.to_nir(m, type_check=False)
    assert len(graph.nodes) == 3
    assert isinstance(graph.nodes["input_tensor"], nir.Input)
    assert isinstance(graph.nodes["_0"], nir.Conv1d)
    assert isinstance(graph.nodes["output"], nir.Output)
    assert len(graph.edges) == 2


def test_flatten():
    m = norse.SequentialState(torch.nn.Flatten())
    # type_check=False because Flatten is created without input_shape
    graph = norse.to_nir(m, type_check=False)
    assert len(graph.nodes) == 3
    assert isinstance(graph.nodes["input_tensor"], nir.Input)
    assert isinstance(graph.nodes["_0"], nir.Flatten)
    assert isinstance(graph.nodes["output"], nir.Output)
    assert len(graph.edges) == 2


def test_avgpool2d():
    m = norse.SequentialState(torch.nn.AvgPool2d(kernel_size=2))
    # type_check=False because AvgPool2d is created without input_shape
    graph = norse.to_nir(m, type_check=False)
    assert len(graph.nodes) == 3
    assert isinstance(graph.nodes["input_tensor"], nir.Input)
    assert isinstance(graph.nodes["_0"], nir.AvgPool2d)
    assert np.array_equal(graph.nodes["_0"].kernel_size, np.array([2, 2]))
    assert np.array_equal(graph.nodes["_0"].stride, np.array([2, 2]))
    assert np.array_equal(graph.nodes["_0"].padding, np.array([0, 0]))
    assert isinstance(graph.nodes["output"], nir.Output)
    assert len(graph.edges) == 2


def test_sequential():
    m = norse.SequentialState(
        norse.LIFBoxCell(),
        torch.nn.Linear(10, 2),
        norse.LIBoxCell(),
        torch.nn.Linear(2, 1),
    )
    # type_check=False because neuron models lack shape information
    graph = norse.to_nir(m, type_check=False)
    assert len(graph.nodes) == 6  # 4 + 2 for input and output
    assert isinstance(graph.nodes["input_tensor"], nir.Input)
    assert isinstance(graph.nodes["_0"], nir.LIF)
    assert isinstance(graph.nodes["_1"], nir.Affine)
    assert isinstance(graph.nodes["_2"], nir.LI)
    assert isinstance(graph.nodes["_3"], nir.Affine)
    assert isinstance(graph.nodes["output"], nir.Output)
    assert len(graph.edges) == 5


def test_torch_subclass():
    class TorchSubclassModel(torch.nn.Module):
        def __init__(self):
            super(TorchSubclassModel, self).__init__()

            self.lif0 = norse.LIFBoxCell()
            self.l0 = torch.nn.Linear(10, 2)
            self.lif1 = norse.LIBoxCell()
            self.l1 = torch.nn.Linear(2, 1)

            self.states = [None, None]

        def forward(self, x):
            z, self.states[0] = self.lif0(x, self.states[0])
            z = self.l0(z)
            z, self.states[1] = self.lif1(x, self.states[1])
            z = self.l1(z)
            return z

    m = TorchSubclassModel()
    graph = norse.to_nir(m, type_check=False)
    assert len(graph.nodes) == 6  # 4 + 2 for input and output
    assert isinstance(graph.nodes["x"], nir.Input)
    assert isinstance(graph.nodes["lif0"], nir.LIF)
    assert isinstance(graph.nodes["l0"], nir.Affine)
    assert isinstance(graph.nodes["lif1"], nir.LI)
    assert isinstance(graph.nodes["l1"], nir.Affine)
    assert isinstance(graph.nodes["output"], nir.Output)
    assert len(graph.edges) == 5


def test_linear():
    in_features = 2
    out_features = 3
    m = torch.nn.Linear(in_features, out_features, bias=True)
    m2 = torch.nn.Linear(in_features, out_features, bias=True)
    node = norse.to_nir(m)
    assert isinstance(node, nir.Affine)
    assert node.weight.shape == (out_features, in_features)
    assert node.bias.shape == m2.bias.shape


def test_li_sequential():
    network = norse.SequentialState(norse.LICell(), torch.nn.Linear(1, 1))
    # type_check=False because LIFCell has no inherent shape information
    # (neurons are element-wise and work with any input size)
    graph = norse.to_nir(network, type_check=False)
    assert len(graph.nodes) == 4  # 2 + 2 for input and output
    assert isinstance(graph.nodes["input_tensor"], nir.Input)
    assert isinstance(graph.nodes["_0"], nir.CubaLI)
    assert isinstance(graph.nodes["_1"], nir.Affine)
    assert isinstance(graph.nodes["output"], nir.Output)
    assert len(graph.edges) == 3


def test_li_varying_time_scaling_factor():
    p = norse.LIBoxParameters(
        tau_mem_inv=torch.tensor([900.0]), v_leak=torch.tensor([0.0])
    )
    m = norse.LIBoxCell(p)
    node = norse.to_nir(m, time_scaling_factor=1.0)
    assert isinstance(node, nir.LI)
    assert np.allclose(node.tau, 1.0 / p.tau_mem_inv.numpy())
    assert isinstance(node.tau, np.ndarray)
    assert np.allclose(node.v_leak, p.v_leak.numpy())
    assert isinstance(node.v_leak, np.ndarray)
    node = norse.to_nir(m, time_scaling_factor=0.5)
    assert np.allclose(node.tau, 0.5 / p.tau_mem_inv.numpy())
    assert isinstance(node.tau, np.ndarray)
    assert np.allclose(node.v_leak, p.v_leak.numpy())
    assert isinstance(node.v_leak, np.ndarray)


def test_lif_sequential():
    network = norse.SequentialState(norse.LIFCell(), torch.nn.Linear(1, 1))
    # type_check=False because LIFCell has no inherent shape information
    # (neurons are element-wise and work with any input size)
    graph = norse.to_nir(network, type_check=False)
    assert len(graph.nodes) == 4  # 2 + 2 for input and output
    assert isinstance(graph.nodes["input_tensor"], nir.Input)
    assert isinstance(graph.nodes["_0"], nir.CubaLIF)
    assert isinstance(graph.nodes["_1"], nir.Affine)
    assert isinstance(graph.nodes["output"], nir.Output)
    assert len(graph.edges) == 3


def test_lif_varying_time_scaling_factor():
    p = norse.LIFParameters(
        tau_mem_inv=torch.tensor([100.0]),
        tau_syn_inv=torch.tensor([100.0]),
        v_leak=torch.tensor([0.0]),
    )
    m = norse.LIFCell(p)
    node = norse.to_nir(m, time_scaling_factor=1.0)
    assert isinstance(node, nir.CubaLIF)
    assert np.allclose(node.tau_mem, 1.0 / p.tau_mem_inv.numpy())
    assert isinstance(node.tau_mem, np.ndarray)
    assert np.allclose(node.tau_syn, 1.0 / p.tau_syn_inv.numpy())
    assert isinstance(node.tau_syn, np.ndarray)
    assert np.allclose(node.v_leak, p.v_leak.numpy())
    assert isinstance(node.v_leak, np.ndarray)
    node = norse.to_nir(m, time_scaling_factor=0.5)
    assert np.allclose(node.tau_mem, 0.5 / p.tau_mem_inv.numpy())
    assert isinstance(node.tau_mem, np.ndarray)
    assert np.allclose(node.tau_syn, 0.5 / p.tau_syn_inv.numpy())
    assert isinstance(node.tau_syn, np.ndarray)
    assert np.allclose(node.v_leak, p.v_leak.numpy())
    assert isinstance(node.v_leak, np.ndarray)


def test_lif_box_varying_time_scaling_factor():
    p = norse.LIFBoxParameters(
        tau_mem_inv=torch.tensor([100.0]), v_leak=torch.tensor([0.0])
    )
    m = norse.LIFBoxCell(p)
    node = norse.to_nir(m, time_scaling_factor=1.0)
    assert isinstance(node, nir.LIF)
    assert np.allclose(node.tau, 1.0 / p.tau_mem_inv.numpy())
    assert isinstance(node.tau, np.ndarray)
    assert np.allclose(node.v_leak, p.v_leak.numpy())
    assert isinstance(node.v_leak, np.ndarray)
    node = norse.to_nir(m, time_scaling_factor=0.5)
    assert np.allclose(node.tau, 0.5 / p.tau_mem_inv.numpy())
    assert isinstance(node.tau, np.ndarray)
    assert np.allclose(node.v_leak, p.v_leak.numpy())
    assert isinstance(node.v_leak, np.ndarray)


def test_lif_box_v_reset():
    p = norse.LIFBoxParameters(
        tau_mem_inv=torch.tensor([100.0, 200.0]),
        v_leak=torch.tensor([0.0, 0.0]),
        v_reset=torch.tensor([0.0, 0.0]),
    )
    m = norse.LIFBoxCell(p)
    node = norse.to_nir(m, time_scaling_factor=1.0)
    assert isinstance(node, nir.LIF)
    assert np.allclose(node.tau, 1.0 / p.tau_mem_inv.numpy())
    assert isinstance(node.tau, np.ndarray)
    assert np.allclose(node.v_leak, p.v_leak.numpy())
    assert isinstance(node.v_leak, np.ndarray)
    assert np.allclose(node.v_reset, p.v_reset.numpy())
    assert isinstance(node.v_reset, np.ndarray)


def test_lif_box_v_reset_default():
    p = norse.LIFBoxParameters(
        tau_mem_inv=torch.tensor([100.0, 200.0]), v_leak=torch.tensor([0.0, 0.0])
    )
    m = norse.LIFBoxCell(p)
    node = norse.to_nir(m, time_scaling_factor=1.0)
    assert isinstance(node, nir.LIF)
    assert np.allclose(node.tau, 1.0 / p.tau_mem_inv.numpy())
    assert isinstance(node.tau, np.ndarray)
    assert np.allclose(node.v_leak, p.v_leak.numpy())
    assert isinstance(node.v_leak, np.ndarray)
    assert np.allclose(node.v_reset, np.zeros_like(p.v_leak.numpy()))
    assert isinstance(node.v_reset, np.ndarray)


def test_avgpool2d_tuple_kernel():
    m = norse.SequentialState(torch.nn.AvgPool2d(kernel_size=(2, 3)))
    graph = norse.to_nir(m, type_check=False)
    node = graph.nodes["_0"]
    assert np.array_equal(node.kernel_size, np.array([2, 3]))
    assert np.array_equal(node.stride, np.array([2, 3]))


def test_conv2d_no_bias():
    m = norse.SequentialState(torch.nn.Conv2d(3, 4, 3, bias=False))
    graph = norse.to_nir(m, type_check=False)
    node = graph.nodes["_0"]
    assert isinstance(node, nir.Conv2d)
    assert node.bias.shape == (4,)
    assert np.allclose(node.bias, np.zeros(4))
    assert node.bias.dtype == node.weight.dtype


def test_lif_box_scalar_tau_mem_inv():
    # A 0-dim scalar tau_mem_inv alongside [1]-shaped thresholds: the exported
    # shape has to come from broadcasting all parameters, not from tau_mem_inv.
    p = norse.LIFBoxParameters(
        tau_mem_inv=torch.as_tensor(50.0).float(),
        v_th=torch.tensor([0.1]),
        v_leak=torch.tensor([0.0]),
        v_reset=torch.tensor([0.0]),
    )
    assert p.tau_mem_inv.shape == torch.Size([])
    m = norse.LIFBoxCell(p)
    node = norse.to_nir(m, type_check=False)
    assert isinstance(node, nir.LIF)
    assert np.allclose(node.tau, 1.0 / 50.0)
    assert np.allclose(node.v_threshold, 0.1)
    assert node.r.shape == (1,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device available")
@pytest.mark.parametrize(
    "model",
    [
        lambda: norse.SequentialState(torch.nn.Linear(3, 4), norse.LIFBoxCell()),
        lambda: norse.SequentialState(
            torch.nn.Linear(3, 4, bias=False), norse.LIFCell()
        ),
        lambda: norse.SequentialState(torch.nn.Linear(3, 4), norse.LICell()),
        lambda: norse.SequentialState(torch.nn.Linear(3, 4), norse.LIBoxCell()),
        lambda: norse.SequentialState(torch.nn.Conv2d(2, 4, 3), norse.IAFCell()),
        lambda: norse.SequentialState(torch.nn.Conv1d(2, 4, 3, bias=False)),
    ],
)
def test_export_cuda_model(model):
    # Parameters of a model on the GPU must be copied to the host before
    # being converted to numpy arrays.
    graph = norse.to_nir(model().to("cuda"), type_check=False)
    for node in graph.nodes.values():
        for value in vars(node).values():
            assert not isinstance(value, torch.Tensor)
