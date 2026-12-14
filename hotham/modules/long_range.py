import torch
import math


class LongRange(torch.nn.Module):
    def __init__(self, irreps_node, para):
        super().__init__()
        self.cutoff_length = para.longrange_cutoff

        self.k_cutoff = 2 * math.pi / self.cutoff_length

        # Log-uniform initialization including both endpoints; widths remain trainable.
        minimum, maximum, count = para.longrange_range
        shifts = torch.logspace(math.log10(minimum), math.log10(maximum),
                                steps=count, dtype=para.torch_float_dtype)
        amplitudes = 0.2750 * minimum / shifts
        weights = amplitudes * math.pi**1.5 * shifts**3
        channel_indices = []
        channels = 0
        for multiplicity, irrep in irreps_node:
            for _ in range(multiplicity):
                channel_indices.extend([channels] * (2 * irrep.l + 1))
                channels += 1
        self.register_buffer("component_channels", torch.tensor(channel_indices, dtype=torch.long),
                             persistent=False)
        self.wl = torch.nn.Parameter(weights.repeat(channels, 1))
        self.sl = torch.nn.Parameter((-torch.log(2 / shifts)).repeat(channels, 1))

    def forward(self, x, data):
        device = x.device
        dtype = x.dtype
        box = data.lattice.to(device=device, dtype=torch.float64)
        reciprocal = 2 * math.pi * torch.linalg.inv(box).T
        volume = torch.linalg.det(box).abs().to(dtype)
        # n_i = k dot a_i / (2*pi), also for nonorthogonal cells.
        bounds = torch.ceil(torch.linalg.vector_norm(box, dim=1) / self.cutoff_length).long().tolist()
        axes = [torch.arange(-limit, limit + 1, device=device) for limit in bounds]
        indices = torch.cartesian_prod(*axes)
        i, j, k = indices.unbind(dim=1)
        half = (i > 0) | ((i == 0) & ((j > 0) | ((j == 0) & (k > 0))))
        vectors = indices[half].to(box.dtype) @ reciprocal
        squared = vectors.square().sum(dim=1)
        # Include points on the cutoff sphere up to floating-point roundoff.
        inside = squared <= self.k_cutoff**2 * (1 + 32 * torch.finfo(box.dtype).eps)
        kvec = vectors[inside].to(dtype)
        k_sq = squared[inside].to(dtype)

        k_dot_r = data.pos.to(dtype) @ kvec.T
        cos_k_dot_r = torch.cos(k_dot_r)
        sin_k_dot_r = torch.sin(k_dot_r)

        # One radial kernel per irrep copy, shared across its magnetic components.
        gaussians = torch.exp(-k_sq[:, None, None] * torch.exp(2 * self.sl))
        kernels = (gaussians * self.wl).sum(dim=-1) / volume
        multiplier = kernels.index_select(1, self.component_channels)
        real = (cos_k_dot_r.T @ x) * multiplier
        imag = (sin_k_dot_r.T @ x) * multiplier
        # Reconstruct both +k and -k for all feature channels.
        return 2 * (cos_k_dot_r @ real + sin_k_dot_r @ imag)
