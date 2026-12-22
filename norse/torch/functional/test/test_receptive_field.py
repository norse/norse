import platform
import pytest

import torch
from norse.torch.functional import receptive_field


def test_spatial_rf():
    rf = receptive_field.spatial_receptive_field(1, 0, 1, 0, 0, size=9)
    assert rf.shape == (9, 9)


@pytest.mark.parametrize(
    "n_scales, n_angles, n_ratios, n_derivatives",
    [
        (a, b, c, d)
        for a in range(1, 4)
        for b in range(1, 4)
        for c in range(1, 4)
        for d in [[(0, 0)], [(0, 0), (1, 0)]]
    ],
)
def test_spatial_parameters_redundant_angles(
    n_scales, n_angles, n_ratios, n_derivatives
):
    scales = (2 ** torch.arange(n_scales)).float()
    angles = torch.linspace(0, torch.pi - torch.pi / n_angles, n_angles).float()
    ratios = (2 ** torch.arange(n_ratios)).float()
    params = receptive_field.spatial_parameters(
        scales=scales,
        angles=angles,
        ratios=ratios,
        derivatives=n_derivatives,
        include_replicas=False,
    )
    assert params.shape == (
        n_scales * (n_angles - 1) * (n_ratios - 1) * len(n_derivatives)
        + n_scales * n_ratios * len(n_derivatives),
        7,
    )

    params = receptive_field.spatial_parameters(
        scales=scales,
        angles=angles,
        ratios=ratios,
        derivatives=n_derivatives,
        include_replicas=True,
    )
    assert params.shape == (n_scales * n_angles * n_ratios * len(n_derivatives), 7)


def test_gaussian_kernel_backwards():
    angle = torch.tensor([1.0], requires_grad=True)
    ratio = torch.tensor([2.0], requires_grad=True)
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    c = receptive_field.covariance_matrix(ratio, 1 / ratio, angle)
    kernel = receptive_field.gaussian_kernel(9, c, x, y)
    assert kernel.shape == (9, 9)
    assert kernel.requires_grad

    kernel.sum().backward()
    assert angle.grad is not None and angle.grad != 0
    assert ratio.grad is not None and ratio.grad != 0
    assert x.grad is not None and x.grad != 0
    assert y.grad is not None and y.grad != 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda device")
def test_gaussian_kernel_backwards_cuda():
    angle = torch.tensor([1.0], requires_grad=True, device="cuda")
    ratio = torch.tensor([2.0], requires_grad=True, device="cuda")
    x = torch.tensor([1.0], requires_grad=True, device="cuda")
    y = torch.tensor([1.0], requires_grad=True, device="cuda")
    c = receptive_field.covariance_matrix(ratio, 1 / ratio, angle)
    kernel = receptive_field.gaussian_kernel(9, c, x, y)
    assert kernel.shape == (9, 9)
    assert kernel.requires_grad

    kernel.sum().backward()
    assert angle.grad is not None and angle.grad != 0
    assert angle.grad.device.type == "cuda"
    assert ratio.grad is not None and ratio.grad != 0
    assert ratio.grad.device.type == "cuda"
    assert x.grad is not None and x.grad != 0
    assert x.grad.device.type == "cuda"
    assert y.grad is not None and y.grad != 0
    assert y.grad.device.type == "cuda"


@pytest.mark.skipif(platform.system() == "Darwin", reason="Mac test failing")
def test_spatial_rf_backward():
    angle = torch.tensor([0.0], requires_grad=True)
    ratio = torch.tensor([2.0], requires_grad=True)
    scale = torch.tensor([1.0], requires_grad=True)
    # Use off-center coordinates: a centered normalized Gaussian sums to 1
    # regardless of small shifts, giving zero gradient. Off-center fields
    # have non-zero gradients because shifts change domain coverage.
    x = torch.tensor([0.5], requires_grad=True)
    y = torch.tensor([0.5], requires_grad=True)

    rf = receptive_field.spatial_receptive_field(scale, angle, ratio, x, y, 9)
    assert rf.shape == (9, 9)
    assert rf.requires_grad

    rf.sum().backward()
    assert angle.grad is not None and angle.grad != 0
    assert ratio.grad is not None and ratio.grad != 0
    assert scale.grad is not None and scale.grad != 0
    assert x.grad is not None and x.grad != 0
    assert y.grad is not None and y.grad != 0


def test_covariance_backward():
    ratio = torch.tensor([2.0], requires_grad=True)
    angle = torch.tensor([3.0], requires_grad=True)
    c = receptive_field.covariance_matrix(ratio, 1 / ratio, angle)
    c.sum().backward()
    assert ratio.grad is not None and ratio.grad != 0
    assert angle.grad is not None and angle.grad != 0


def test_derive_backward():
    field = torch.randn(9, 9, requires_grad=True)
    angle = torch.tensor([0.0], requires_grad=True)
    out = receptive_field.derive_kernel(field, angle)
    out.sum().backward()
    assert angle.grad is not None and angle.grad != 0
    assert field.grad is not None and not torch.all(torch.eq(field.grad, 0))


def test_spatial_parameters_derivative():
    scales = torch.tensor([0.2, 0.5, 1.0], requires_grad=True)
    angles = torch.tensor([0.0, 0.5 * torch.pi, torch.pi], requires_grad=True)
    ratios = torch.tensor([0.2, 0.5, 1.0], requires_grad=True)
    x = torch.tensor([0.0, 0.0], requires_grad=True)
    y = torch.tensor([0.0, 0.0], requires_grad=True)

    derivatives = 1
    sp = receptive_field.spatial_parameters(
        scales, angles, ratios, derivatives, x, y, include_replicas=True
    )
    assert sp.shape == (324, 7)
    sp = receptive_field.spatial_parameters(
        scales,
        angles,
        ratios,
        [(0, 0), (1, 0), (0, 1), (1, 1)],
        x,
        y,
        include_replicas=True,
    )
    assert sp.shape == (432, 7)
    sp.sum().backward()
    assert not sp.grad_fn is None

    assert scales.grad_fn is None
    assert angles.grad_fn is None
    assert ratios.grad_fn is None
    assert x.grad_fn is None
    assert y.grad_fn is None


def test_generate_fields():
    p = torch.tensor([[1, 1, 1, 1, 1, 1, 1.0]], requires_grad=True)
    f = receptive_field.spatial_receptive_fields_with_derivatives(p, 9)
    assert f.shape == (1, 9, 9)
    f.sum().backward()
    assert p.grad is not None
    assert p.grad_fn is None


def test_temporal_scale_distribution_c_branch():
    scales = receptive_field.temporal_scale_distribution(4, min_scale=1, c=2.0)
    assert scales.shape == (4,)
    # mu = sqrt(tau) with tau on a c^2 ladder, so mu ratios are c
    assert torch.allclose(scales[1:] / scales[:-1], torch.full((3,), 2.0))
    assert scales[0].item() == pytest.approx(1.0)


def test_temporal_scale_distribution_max_scale_spans_the_range():
    scales = receptive_field.temporal_scale_distribution(
        4, min_scale=1.0, max_scale=4.0
    )
    assert torch.all(scales[1:] > scales[:-1])
    assert scales[0].item() == pytest.approx(1.0)
    assert scales[-1].item() == pytest.approx(2.0)  # sqrt(max_scale)


def test_temporal_scale_distribution_single_scale():
    assert receptive_field.temporal_scale_distribution(
        1, min_scale=4.0
    ).tolist() == pytest.approx([2.0])
    assert receptive_field.temporal_scale_distribution(
        1, min_scale=1.0, max_scale=4.0
    ).tolist() == pytest.approx([1.0])


def test_spatial_parameters_accepts_list_inputs():
    """spatial_parameters should accept plain lists and convert them to tensors."""
    params = receptive_field.spatial_parameters(
        scales=[1.0, 2.0],
        angles=[0.0, 1.0],
        ratios=[2.0],
        derivatives=[(0, 0)],
        x=[0.0],
        y=[0.0],
        include_replicas=True,
    )
    assert params.shape == (4, 7)
    assert params.device.type == "cpu"


def test_spatial_parameters_default_centers_not_shared():
    """Default x/y values should not be mutable shared state between calls."""
    scales = torch.tensor([1.0])
    angles = torch.tensor([0.0])
    ratios = torch.tensor([2.0])

    # First call with defaults
    p1 = receptive_field.spatial_parameters(
        scales, angles, ratios, [(0, 0)], include_replicas=True
    )
    # Second call with explicit zeros — should produce identical results
    p2 = receptive_field.spatial_parameters(
        scales,
        angles,
        ratios,
        [(0, 0)],
        x=torch.tensor([0.0]),
        y=torch.tensor([0.0]),
        include_replicas=True,
    )
    assert torch.equal(p1, p2)

    # Verify that modifying the output of one call doesn't affect another
    p1[0, 3] = 999.0  # modify x column
    p3 = receptive_field.spatial_parameters(
        scales, angles, ratios, [(0, 0)], include_replicas=True
    )
    assert p3[0, 3] == 0.0


def test_spatial_parameters_device_normalization():
    """All inputs should be moved to the same device as scales."""
    scales = torch.tensor([1.0, 2.0])
    # Pass other params as CPU tensors — they should be moved to scales' device
    params = receptive_field.spatial_parameters(
        scales=scales,
        angles=torch.tensor([0.0]),
        ratios=torch.tensor([2.0]),
        derivatives=[(0, 0)],
        x=torch.tensor([0.0]),
        y=torch.tensor([0.0]),
        include_replicas=True,
    )
    assert params.device == scales.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda device")
def test_spatial_parameters_cuda_device_consistency():
    """When scales is on CUDA, all other inputs should be moved to CUDA."""
    scales = torch.tensor([1.0, 2.0], device="cuda")
    params = receptive_field.spatial_parameters(
        scales=scales,
        angles=[0.0],  # list — should be converted and moved to CUDA
        ratios=torch.tensor([2.0]),  # CPU tensor — should be moved to CUDA
        derivatives=[(0, 0)],
        include_replicas=True,
    )
    assert params.device.type == "cuda"


def test_spatial_rf_scale_and_angle():
    """Rotating a receptive field by 90° should match torch.rot90."""
    common = dict(
        ratio=torch.tensor(2.0),
        x=torch.tensor(0.0),
        y=torch.tensor(0.0),
        size=33,
        domain=8,
    )
    field = receptive_field.spatial_receptive_field(
        scale=torch.tensor(2.0), angle=torch.tensor(0.0), **common
    )
    rotated = receptive_field.spatial_receptive_field(
        scale=torch.tensor(2.0), angle=torch.tensor(torch.pi / 2), **common
    )
    assert field.sum().item() == pytest.approx(1.0)
    assert torch.allclose(torch.rot90(field, 1), rotated, atol=1e-5)

    coordinates = torch.linspace(-8, 8, 33)

    def variance(scale):
        isotropic = receptive_field.spatial_receptive_field(
            scale=torch.tensor(scale),
            angle=torch.tensor(0.0),
            ratio=torch.tensor(1.0),
            x=torch.tensor(0.0),
            y=torch.tensor(0.0),
            size=33,
            domain=8,
        )
        return (isotropic * coordinates.pow(2)[:, None]).sum()

    assert (variance(4.0) / variance(1.0)).item() == pytest.approx(4.0, rel=1e-3)


def test_analytical_derivative_matches_numerical():
    """Analytical derivatives should closely match numerical approximation."""
    scale = torch.tensor(2.0)
    angle = torch.tensor(0.3)
    ratio = torch.tensor(1.5)
    x = torch.tensor(0.0)
    y = torch.tensor(0.0)
    size = 33
    domain = 8.0

    # Compute Gaussian (dx=0, dy=0)
    gaussian = receptive_field.spatial_receptive_field(
        scale, angle, ratio, x, y, size, dx=0, dy=0, domain=domain
    )

    # Numerical derivative using the old derive_kernel approach
    numerical_dx = receptive_field.derive_kernel(gaussian, angle)
    numerical_dx = numerical_dx * receptive_field.calculate_normalization(
        1, scale, 1.0
    )

    # Analytical derivative
    analytical_dx = receptive_field.spatial_receptive_field(
        scale, angle, ratio, x, y, size, dx=1, dy=0, domain=domain, gamma=1.0
    )

    # They should be close (numerical has discretization error)
    assert torch.allclose(analytical_dx, numerical_dx, atol=1e-2, rtol=1e-2)


def test_analytical_derivative_second_order():
    """Second-order analytical derivatives should be smooth and continuous."""
    scale = torch.tensor(2.0)
    angle = torch.tensor(0.0)
    ratio = torch.tensor(1.0)
    x = torch.tensor(0.0)
    y = torch.tensor(0.0)

    # First derivative
    d1 = receptive_field.spatial_receptive_field(
        scale, angle, ratio, x, y, 33, dx=1, dy=0, domain=8.0
    )
    # Second derivative
    d2 = receptive_field.spatial_receptive_field(
        scale, angle, ratio, x, y, 33, dx=2, dy=0, domain=8.0
    )

    # Second derivative of a Gaussian should have negative center (Mexican hat)
    assert d2[16, 16] < 0  # center pixel
    # First derivative should be zero at center (symmetric)
    assert abs(d1[16, 16].item()) < 1e-6


def test_gamma_affects_normalization():
    """Gamma parameter should control scale normalization strength."""
    scale = torch.tensor(2.0)
    angle = torch.tensor(0.0)
    ratio = torch.tensor(1.0)
    x = torch.tensor(0.0)
    y = torch.tensor(0.0)

    # Same derivative order, different gamma
    d_gamma1 = receptive_field.spatial_receptive_field(
        scale, angle, ratio, x, y, 33, dx=2, dy=0, domain=8.0, gamma=1.0
    )
    d_gamma0 = receptive_field.spatial_receptive_field(
        scale, angle, ratio, x, y, 33, dx=2, dy=0, domain=8.0, gamma=0.0
    )

    # Different gamma should produce different normalizations
    assert not torch.allclose(d_gamma1, d_gamma0)

    # The ratio should be related to the normalization factor
    norm_g1 = receptive_field.calculate_normalization(2, scale, 1.0)
    norm_g0 = receptive_field.calculate_normalization(2, scale, 0.0)
    expected_ratio = (norm_g1 / norm_g0).item()
    actual_ratio = (d_gamma1.abs().sum() / d_gamma0.abs().sum()).item()
    assert actual_ratio == pytest.approx(expected_ratio, rel=1e-4)


def test_batched_matches_loop():
    """Batched generation should produce identical results to per-field loop."""
    torch.manual_seed(42)
    n = 10
    combinations = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0, 0.0, 0, 0],
            [2.0, 0.5, 2.0, 0.1, -0.1, 1, 0],
            [1.5, 1.0, 1.5, -0.2, 0.2, 0, 1],
            [3.0, 0.0, 3.0, 0.0, 0.0, 1, 1],
            [0.5, 2.0, 0.5, 0.3, 0.3, 2, 0],
            [2.5, 0.3, 1.0, 0.0, 0.0, 0, 2],
            [1.0, 1.5, 2.0, -0.1, 0.1, 1, 0],
            [4.0, 0.8, 1.2, 0.2, -0.2, 0, 0],
            [1.2, 2.5, 0.8, 0.0, 0.0, 2, 1],
            [3.5, 0.1, 2.5, -0.3, -0.3, 0, 1],
        ]
    )

    # Batched computation
    batched = receptive_field.spatial_receptive_fields_with_derivatives(
        combinations, size=17, domain=4.0
    )

    # Loop computation (reference)
    looped = torch.stack(
        [
            receptive_field.spatial_receptive_field(
                scale=p[0],
                angle=p[1],
                ratio=p[2],
                x=p[3],
                y=p[4],
                size=17,
                dx=int(p[5]),
                dy=int(p[6]),
                domain=4.0,
            )
            for p in combinations
        ]
    )

    assert batched.shape == looped.shape
    assert torch.allclose(batched, looped, atol=1e-5)


def test_batched_backward():
    """Batched generation should support gradient flow."""
    combinations = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0, 0.0, 0, 0],
            [2.0, 0.5, 2.0, 0.1, -0.1, 1, 0],
            [1.5, 1.0, 1.5, -0.2, 0.2, 0, 1],
        ],
        requires_grad=True,
    )

    fields = receptive_field.spatial_receptive_fields_with_derivatives(
        combinations, size=9, domain=4.0
    )
    assert fields.shape == (3, 9, 9)
    assert fields.requires_grad

    fields.sum().backward()
    assert combinations.grad is not None
    assert combinations.grad.abs().sum() > 0


def test_covariance_matrix_differentiable():
    """covariance_matrix should support gradient flow via torch.stack."""
    sigma1 = torch.tensor(2.0, requires_grad=True)
    sigma2 = torch.tensor(0.5, requires_grad=True)
    phi = torch.tensor(0.3, requires_grad=True)

    cov = receptive_field.covariance_matrix(sigma1, sigma2, phi)
    assert cov.shape == (2, 2)

    cov.sum().backward()
    assert sigma1.grad is not None and sigma1.grad != 0
    assert sigma2.grad is not None and sigma2.grad != 0
    assert phi.grad is not None and phi.grad != 0


def test_covariance_matrix_symmetry():
    """Covariance matrix should be symmetric."""
    cov = receptive_field.covariance_matrix(
        torch.tensor(2.0), torch.tensor(0.5), torch.tensor(0.7)
    )
    assert torch.allclose(cov, cov.T)
    assert torch.allclose(cov[0, 1], cov[1, 0])


def test_hermite_polynomial_values():
    """Hermite polynomials should match known values."""
    x = torch.tensor([0.0, 1.0, 2.0])

    # He_0(x) = 1
    h0 = receptive_field._hermite_polynomial(0, x)
    assert torch.allclose(h0, torch.ones_like(x))

    # He_1(x) = x
    h1 = receptive_field._hermite_polynomial(1, x)
    assert torch.allclose(h1, x)

    # He_2(x) = x^2 - 1
    h2 = receptive_field._hermite_polynomial(2, x)
    assert torch.allclose(h2, x**2 - 1)

    # He_3(x) = x^3 - 3x
    h3 = receptive_field._hermite_polynomial(3, x)
    assert torch.allclose(h3, x**3 - 3 * x)
