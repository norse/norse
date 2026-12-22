"""
A module for creating receptive fields.
"""

from typing import List, Tuple, Union, Optional

import torch

from norse.torch.functional.scale_space import geometric_variance_ladder


def gaussian_kernel(
    size: int, c: torch.Tensor, x: torch.Tensor, y: torch.Tensor, domain: int = 8
) -> torch.Tensor:
    """
    Efficiently creates a differentiable 2d gaussian kernel.

    Arguments:
      size (int): The size of the kernel
      c (torch.Tensor): A 2x2 covariance matrix describing the eccentricity of the gaussian
      x (torch.Tensor): The receptive's field center position in x-axis
      y (torch.Tensor): The receptive's field center position in y-axis
      domain (int): The domain of the kernel. Defaults to 8 (sampling -8 to 8).
    """
    ci = torch.linalg.inv(c)
    cd = torch.linalg.det(c)
    fraction = 1 / (2 * torch.pi * torch.sqrt(cd))
    a = torch.linspace(-domain, domain, size).to(c.device)
    xs, ys = torch.meshgrid(a, a, indexing="xy")
    xs = xs - x
    ys = ys - y
    coo = torch.stack([xs, ys], dim=2)
    b = torch.einsum("bimj,jk->bik", -coo.unsqueeze(2), ci)
    a = torch.einsum("bij,bij->bi", b, coo)
    return fraction * torch.exp(a / 2)


def covariance_matrix(
    sigma1: torch.Tensor, sigma2: torch.Tensor, phi: torch.Tensor
) -> torch.Tensor:
    """
    Creates a 2-dimensional covariance matrix given two variances and an angle for the major axis.
    """
    lambda1 = torch.as_tensor(sigma1) ** 2
    lambda2 = torch.as_tensor(sigma2) ** 2
    phi = torch.as_tensor(phi)
    cxx = lambda1 * phi.cos() ** 2 + lambda2 * phi.sin() ** 2
    cxy = (lambda1 - lambda2) * phi.cos() * phi.sin()
    cyy = lambda1 * phi.sin() ** 2 + lambda2 * phi.cos() ** 2
    # Build (2, 2) matrix using stack (differentiable, unlike item assignment)
    cov = torch.stack(
        [
            torch.stack([cxx, cxy], dim=-1),
            torch.stack([cxy, cyy], dim=-1),
        ],
        dim=-2,
    )
    # Squeeze singleton batch dims to match legacy (2, 2) output shape
    while cov.dim() > 2 and cov.shape[0] == 1:
        cov = cov.squeeze(0)
    return cov


def derive_kernel(kernel, angle) -> torch.Tensor:
    """
    Takes the spatial derivative at a given angle using numerical approximation.

    .. deprecated::
        Use the analytical derivative in :func:`spatial_receptive_field` instead,
        which is exact and fully differentiable.
    """
    dirx = torch.cos(angle)
    diry = torch.sin(angle)
    grady, gradx = torch.gradient(kernel)
    return dirx * gradx + diry * grady


def _hermite_polynomial(n: int, x: torch.Tensor) -> torch.Tensor:
    """Compute the probabilist's Hermite polynomial He_n(x) via recurrence.

    He_0(x) = 1, He_1(x) = x, He_{n+1}(x) = x * He_n(x) - n * He_{n-1}(x)
    """
    if n == 0:
        return torch.ones_like(x)
    if n == 1:
        return x
    he_prev = torch.ones_like(x)
    he_curr = x
    for k in range(1, n):
        he_next = x * he_curr - k * he_prev
        he_prev = he_curr
        he_curr = he_next
    return he_curr


def calculate_normalization(dx: int, scale: float, gamma: float = 1):
    """
    Calculates scale normalization for a spatial receptive field at a given directional derivative
    Lindeberg: Feature detection with automatic scale selection, eq. 20
    https://doi.org/10.1023/A:1008045108935

    Arguments:
        dx (int): The nth directional derivative
        scale (float): The scale of the receptive field
        gamma (float): A normalization parameter
    """
    t = scale**2
    scale_norm = scale ** (dx * (1 - gamma))
    xi_norm = t ** (gamma / 2)
    return scale_norm * xi_norm


def derive_spatial_receptive_field_single(
    field: torch.Tensor, scale: float, angle: float, dx: int, dy: int
) -> torch.Tensor:
    """
    Calculate the derivative of a single spatial receptive field at a given angle and scale with respect to x and y derivatives.

    Example:
    >>> field = spatial_receptive_field(0, 1, 16)
    >>> derived = derive_spatial_receptive_field_xy(field, 0, 1, 1, 0)

    Arguments:
        field (torch.Tensor): The spatial receptive field
        scale (float): The scale of the receptive field
        angle (float): The angle of the receptive field
        dx (int): The x-th derivative
        dy (int): The y-th derivative

    Returns:
        torch.Tensor: The derived spatial receptive field
    """
    derived = field
    dx = int(dx)
    dy = int(dy)
    while dx > 0 or dy > 0:
        if dx > 0:
            derived = derive_kernel(derived, angle) * calculate_normalization(
                1, scale, 1
            )
            dx -= 1
        if dy > 0:
            derived = derive_kernel(
                derived, angle + torch.pi / 2
            ) * calculate_normalization(1, scale, 1)
            dy -= 1
    return derived


def derive_spatial_receptive_field(
    field: torch.Tensor, scale: float, angle: float, derivatives: List[Tuple[int, int]]
) -> torch.Tensor:
    """
    Derive spatial receptive field at a given angle and scale with respect to a list of derivatives.
    Returns a tensor of shape (len(derivatives), size, size), where size is the size of the receptive field.

    Arguments:
        field (torch.Tensor): The spatial receptive field
        scale (float): The scale of the receptive field
        angle (float): The angle of the receptive field
        derivatives (List[Tuple[int, int]]): A list of tuples of derivatives

    Returns:
        torch.Tensor: A list of derived spatial receptive field with the same length as the input list of derivatives
    """
    angle = torch.as_tensor(angle)
    kernels = []
    for dx, dy in derivatives:
        derived = derive_spatial_receptive_field_single(field, scale, angle, dx, dy)
        kernels.append(derived)
    return torch.stack(kernels)


def spatial_receptive_field(
    scale: torch.Tensor,
    angle: torch.Tensor,
    ratio: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    size: int,
    dx: int = 0,
    dy: int = 0,
    domain: float = 10,
    gamma: float = 1.0,
) -> torch.Tensor:
    """
    Creates a (size x size) receptive field kernel at a given scale, angle and ratio with respect to x and y derivatives.

    Derivatives are computed analytically using Hermite polynomials along the
    principal axes of the Gaussian, which is exact and fully differentiable.

    Arguments:
      scale (torch.Tensor): The scale of the field. Defaults to 2.5
      angle (torch.Tensor): The rotation of the kernel in radians
      ratio (torch.Tensor): The eccentricity as a ratio
      x (torch.Tensor): The receptive's field center position in x-axis
      y (torch.Tensor): The receptive's field center position in y-axis
      size (int): The size of the square kernel in pixels
      dx (int): The x-th derivative of the field (along the major axis)
      dy (int): The y-th derivative of the field (along the minor axis)
      domain (float): The initial coordinates from which the field is sampled. Defaults to 8 (sampling -8 to 8).
      gamma (float): Scale normalization parameter. gamma=1 gives full scale normalization, gamma=0 gives none.
    """
    scale = torch.as_tensor(scale, dtype=torch.float32)
    angle = torch.as_tensor(angle, dtype=torch.float32)
    ratio = torch.as_tensor(ratio, dtype=torch.float32)
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    dx = int(dx)
    dy = int(dy)

    device = scale.device

    # Eigenvalues of the covariance matrix along principal axes.
    # covariance_matrix(ratio, 1/ratio, angle) * scale has eigenvalues
    # ratio^2 * scale (major) and scale / ratio^2 (minor).
    lambda1 = ratio**2 * scale
    lambda2 = scale / ratio**2

    # Coordinate grid centered on the receptive field
    a = torch.linspace(-domain, domain, size, device=device, dtype=torch.float32)
    xs, ys = torch.meshgrid(a, a, indexing="xy")
    xs = xs - x
    ys = ys - y

    # Project onto principal axes (eigenvectors of the covariance matrix)
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    p1 = cos_a * xs + sin_a * ys  # major axis projection
    p2 = -sin_a * xs + cos_a * ys  # minor axis projection

    # Unnormalized Gaussian: exp(-1/2 * (p1^2/lambda1 + p2^2/lambda2))
    gaussian = torch.exp(-0.5 * (p1**2 / lambda1 + p2**2 / lambda2))
    gaussian_sum = gaussian.sum()

    if dx == 0 and dy == 0:
        return gaussian / gaussian_sum

    # Analytical derivative via Hermite polynomials along principal axes.
    # D_{d1}^dx D_{d2}^dy G = G * (-1)^(dx+dy) * He_dx(p1/sqrt(lambda1))
    #   * He_dy(p2/sqrt(lambda2)) * lambda1^(-dx/2) * lambda2^(-dy/2)
    sqrt_l1 = torch.sqrt(lambda1)
    sqrt_l2 = torch.sqrt(lambda2)
    hermite1 = _hermite_polynomial(dx, p1 / sqrt_l1)
    hermite2 = _hermite_polynomial(dy, p2 / sqrt_l2)

    derivative = (
        gaussian
        * hermite1
        * hermite2
        * ((-1) ** (dx + dy))
        * lambda1 ** (-dx / 2.0)
        * lambda2 ** (-dy / 2.0)
    )

    # Normalize by the original Gaussian sum (matches k / k.sum() then derive)
    derivative = derivative / gaussian_sum

    # Apply scale normalization from Lindeberg's theory
    norm = calculate_normalization(dx + dy, scale, gamma)
    return derivative * norm


def _extract_derivatives(
    derivatives: Union[int, List[Tuple[int, int]]],
) -> Tuple[List[Tuple[int, int]], int]:
    if isinstance(derivatives, int):
        if derivatives == 0:
            return [(0, 0)], 0
        else:
            derivative_list = torch.arange(derivatives + 1)
            return (
                torch.cartesian_prod(derivative_list, derivative_list)[
                    :-1
                ].tolist(),  # Remove the final derivative (n, n) since it's higher-order than n
                derivatives,
            )
    elif isinstance(derivatives, list):
        return derivatives, max([max(x, y) for (x, y) in derivatives])
    else:
        raise ValueError(
            f"Derivatives expected either a number or a list of tuples, but got {derivatives}"
        )


def spatial_parameters(
    scales: torch.Tensor,
    angles: torch.Tensor,
    ratios: torch.Tensor,
    derivatives: Union[int, List[Tuple[int, int]]],
    x: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    include_replicas: bool = False,
) -> torch.Tensor:
    """
    Combines the parameters of scales, angles, ratios, x and y coordinates of the center of the rf and derivatives as cartesian products
    to produce a set of parameters for spatial receptive fields.

    Arguments:
        scales (torch.Tensor): The scales of the receptive fields
        angles (torch.Tensor): The angles of the receptive fields
        ratios (torch.Tensor): The ratios of the receptive fields
        derivatives (Union[int, List[Tuple[int, int]]): The derivatives of the receptive fields
        x (Optional[torch.Tensor]): The x-shift of the receptive field center. Defaults to None (centered at 0).
        y (Optional[torch.Tensor]): The y-shift of the receptive field center. Defaults to None (centered at 0).
        include_replicas (bool): If True, includes replicas of the receptive field for ratio 1 (they are symmetric under rotation). Defaults to False.
    """
    scales = torch.as_tensor(scales)
    angles = torch.as_tensor(angles, device=scales.device)
    ratios = torch.as_tensor(ratios, device=scales.device)
    x = torch.as_tensor(x if x is not None else [0.0], device=scales.device)
    y = torch.as_tensor(y if y is not None else [0.0], device=scales.device)

    if include_replicas or not (ratios == 1).any():
        parameters = torch.cartesian_prod(scales, angles, ratios, x, y)
    else:
        mask = ratios != 1
        asymmetric_ratios = ratios[mask]
        symmetric_ratios = ratios[~mask]
        asymmetric_fields = torch.cartesian_prod(
            scales, angles, asymmetric_ratios, x, y
        )
        symmetric_rings = torch.cartesian_prod(
            scales,
            angles[:1],  # We can ignore angles when ratio is 1
            symmetric_ratios,
            x,
            y,
        )
        parameters = torch.cat([asymmetric_fields, symmetric_rings])
    # Add derivatives
    derivatives, _ = _extract_derivatives(derivatives)
    derivatives = torch.tensor(derivatives, device=scales.device).float()
    parameters_repeated = parameters.repeat_interleave(len(derivatives), 0)
    derivatives_repeated = derivatives.repeat(len(parameters), 1)
    return torch.cat([parameters_repeated, derivatives_repeated], 1)


def spatial_receptive_fields_with_derivatives(
    combinations: torch.Tensor,
    size: int,
    domain: float = 1,
    gamma: float = 1.0,
) -> torch.Tensor:
    r"""
    Creates a number of receptive fields based on the spatial parameters and size of the receptive field.

    This is a vectorized implementation that computes all receptive fields in
    parallel rather than looping over each parameter row.

    Arguments:
        combinations (torch.Tensor): Tensor of shape (n, 7) where each row is
            (scale, angle, ratio, x, y, dx, dy).
        size (int): The size of the square kernel in pixels.
        domain (float): The domain of the receptive field. Defaults to 1.
        gamma (float): Scale normalization parameter. Defaults to 1.0.

    Returns:
        torch.Tensor: Tensor of shape (n, size, size) containing the receptive fields.
    """
    combinations = torch.as_tensor(combinations, dtype=torch.float32)
    n = combinations.shape[0]
    device = combinations.device

    scales = combinations[:, 0]
    angles = combinations[:, 1]
    ratios = combinations[:, 2]
    xs_center = combinations[:, 3]
    ys_center = combinations[:, 4]
    dxs = combinations[:, 5].long()
    dys = combinations[:, 6].long()

    # Eigenvalues along principal axes: (n,)
    lambda1 = ratios**2 * scales
    lambda2 = scales / ratios**2
    sqrt_l1 = torch.sqrt(lambda1).view(n, 1, 1)
    sqrt_l2 = torch.sqrt(lambda2).view(n, 1, 1)
    l1 = lambda1.view(n, 1, 1)
    l2 = lambda2.view(n, 1, 1)

    # Coordinate grid: (size, size)
    a = torch.linspace(-domain, domain, size, device=device, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(a, a, indexing="xy")

    # Broadcast to (n, size, size)
    cos_a = torch.cos(angles).view(n, 1, 1)
    sin_a = torch.sin(angles).view(n, 1, 1)
    xs = grid_x.unsqueeze(0) - xs_center.view(n, 1, 1)
    ys = grid_y.unsqueeze(0) - ys_center.view(n, 1, 1)

    # Project onto principal axes: (n, size, size)
    p1 = cos_a * xs + sin_a * ys
    p2 = -sin_a * xs + cos_a * ys

    # Unnormalized Gaussian: (n, size, size)
    gaussian = torch.exp(-0.5 * (p1**2 / l1 + p2**2 / l2))
    gaussian_sum = gaussian.sum(dim=(1, 2), keepdim=True)  # (n, 1, 1)

    # Compute result per unique (dx, dy) group to vectorize Hermite polynomials
    result = torch.zeros(n, size, size, device=device, dtype=torch.float32)
    derivative_pairs = torch.stack([dxs, dys], dim=1)
    unique_pairs = torch.unique(derivative_pairs, dim=0)

    for pair in unique_pairs:
        dx_int = int(pair[0])
        dy_int = int(pair[1])
        mask = (dxs == pair[0]) & (dys == pair[1])
        idx = mask.nonzero(as_tuple=True)[0]

        if dx_int == 0 and dy_int == 0:
            result[idx] = gaussian[idx] / gaussian_sum[idx]
            continue

        hermite1 = _hermite_polynomial(dx_int, p1[idx] / sqrt_l1[idx])
        hermite2 = _hermite_polynomial(dy_int, p2[idx] / sqrt_l2[idx])

        derivative = (
            gaussian[idx]
            * hermite1
            * hermite2
            * ((-1) ** (dx_int + dy_int))
            * l1[idx] ** (-dx_int / 2.0)
            * l2[idx] ** (-dy_int / 2.0)
        )
        derivative = derivative / gaussian_sum[idx]

        norm = calculate_normalization(dx_int + dy_int, scales[idx], gamma)
        result[idx] = derivative * norm.view(-1, 1, 1)

    return result


def temporal_scale_distribution(
    n_scales: int,
    min_scale: float = 1,
    max_scale: Optional[float] = None,
    c: Optional[float] = 1.41421,
):
    r"""
    Provides temporal scales according to [Lindeberg2016].
    The scales will be logarithmic by default, but can be changed by providing other values for c.

    .. math:
        \tau_k = c^{2(k - K)} \tau_{max}
        \mu_k = \sqrt(\tau_k - \tau_{k - 1})

    Arguments:
      n_scales (int): Number of scales to generate
      min_scale (float): The minimum scale
      max_scale (Optional[float]): The maximum scale. Defaults to None. If set, c is ignored.
      c (Optional[float]): The base from which to generate scale values. Should be a value
        between 1 to 2, exclusive. Defaults to sqrt(2). Ignored if max_scale is set.

    .. [Lindeberg2016] Lindeberg 2016, Time-Causal and Time-Recursive Spatio-Temporal
        Receptive Fields, https://link.springer.com/article/10.1007/s10851-015-0613-9.
    """
    if max_scale is not None:
        if n_scales > 1:  # Avoid division by zero when having a single scale
            c = (max_scale / min_scale) ** (1 / (2 * (n_scales - 1)))
        else:
            return torch.tensor([min_scale]).sqrt()
    else:
        max_scale = (c ** (2 * (n_scales - 1))) * min_scale
    return geometric_variance_ladder(n_scales, c, max_scale).sqrt()
