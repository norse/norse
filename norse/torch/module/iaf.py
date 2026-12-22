import torch

from norse.torch.module.snn import SNN, SNNCell
from norse.torch.functional.iaf import (
    iaf_feed_forward_step,
    IAFFeedForwardState,
    IAFParameters,
)


class IAFCell(SNNCell):
    def __init__(self, p: IAFParameters = IAFParameters(), dt: float = 0.001):
        r"""Feedforward step of an integrate-and-fire neuron, computing a single step

        .. math::
            \dot{v} = v

        together with the jump condition

        .. math::
            z = \Theta(v - v_{\text{th}})

        and transition equation

        .. math::
            v = (1-z) v + z v_{\text{reset}}

        Parameters:
            p (IAFParameters): parameters of a leaky integrate and fire neuron
            dt (float): Integration timestep to use (unused, but added for compatibility)
        """
        super().__init__(iaf_feed_forward_step, self.initial_state, p, dt)

    def initial_state(self, input_tensor: torch.Tensor) -> IAFFeedForwardState:
        # clone, so that the parameters shared between modules are not modified
        v = self.p.v_reset.to(input_tensor.device).clone()
        if not v.requires_grad:
            v.requires_grad = True
        return IAFFeedForwardState(v=v)


class IAF(SNN):
    def __init__(self, p: IAFParameters = IAFParameters(), dt: float = 0.001):
        r"""Feedforward step of an integrate-and-fire neuron, computing a single step

        .. math::
            \dot{v} = v

        together with the jump condition

        .. math::
            z = \Theta(v - v_{\text{th}})

        and transition equation

        .. math::
            v = (1-z) v + z v_{\text{reset}}

        Parameters:
            p (IAFParameters): parameters of a leaky integrate and fire neuron
            dt (float): Integration timestep to use (unused, but added for compatibility)
        """
        super().__init__(iaf_feed_forward_step, self.initial_state, p, dt)

    def initial_state(self, input_tensor: torch.Tensor) -> IAFFeedForwardState:
        # clone, so that the parameters shared between modules are not modified
        v = self.p.v_reset.to(input_tensor.device).clone()
        if not v.requires_grad:
            v.requires_grad = True
        return IAFFeedForwardState(v=v)
