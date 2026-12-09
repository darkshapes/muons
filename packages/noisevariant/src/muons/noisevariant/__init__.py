# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

"""Variation noise functions for denoising process."""

import math

import torch
from torch import Generator, Tensor


def mix_noise(
    from_noise: Tensor,
    to_noise: Tensor,
    strength: float,
    slerp: bool = False,
) -> Tensor:
    """Mix two noise tensors using specified method.
    :param from_noise: Source noise tensor
    :param to_noise: Target noise tensor to mix towards
    :param strength: Mixing strength (0.0 to 1.0)
    :param slerp: Mixing method (linear or spherical linear interpolation)
    :returns: Mixed noise tensor
    """

    to_noise = to_noise.to(from_noise.device)

    if slerp:
        from_flat = from_noise.flatten(start_dim=1)
        to_flat = to_noise.flatten(start_dim=1)

        from_norm = torch.norm(from_flat, dim=1, keepdim=True)
        to_norm = torch.norm(to_flat, dim=1, keepdim=True)

        from_unit = from_flat / (from_norm + 1e-8)
        to_unit = to_flat / (to_norm + 1e-8)

        dot = (from_unit * to_unit).sum(dim=1, keepdim=True)
        dot = torch.clamp(dot, -1.0, 1.0)
        theta = torch.acos(dot)

        sin_theta = torch.sin(theta)
        w1 = torch.sin((1 - strength) * theta) / (sin_theta + 1e-8)
        w2 = torch.sin(strength * theta) / (sin_theta + 1e-8)

        mixed_flat = w1 * from_flat + w2 * to_flat
        mixed_noise = mixed_flat.reshape(from_noise.shape)
    else:
        mixed_noise = (1 - strength) * from_noise + strength * to_noise

        scale_factor = math.sqrt((1 - strength) ** 2 + strength**2)
        mixed_noise = mixed_noise / (scale_factor + 1e-8)

    return mixed_noise


def apply_variation_noise(
    latent_sample: Tensor,
    variation_seed: int | None,
    variation_strength: float,
    variation_generator: Generator,
    mask: Tensor | None = None,
    variation_method: str = "linear",
) -> Tensor:
    """Apply variation noise to the latent sample.
    :param latent_sample: Current sample tensor in 3D sequence format [batch, sequence, features]
    :param variation_seed: Seed for variation noise generation. If given, a private
        generator seeded with it is used (reproducible, no global RNG state touched);
        if None, ``variation_generator`` is used as-is (stream-based).
    :param variation_strength: Strength of variation (0.0 to 1.0)
    :param variation_generator: Generator for noise generation. Noise is drawn on
        ``variation_generator.device``; the result is moved to the sample's device.
    :param mask: Optional mask tensor for selective application
    :param variation_method: Mixing method ('linear' or 'slerp')
    :returns: Sample with variation noise applied
    """

    generator = variation_generator
    if variation_seed is not None:
        generator = torch.Generator(device=variation_generator.device).manual_seed(variation_seed)

    variation_noise = torch.randn(
        latent_sample.shape,
        dtype=latent_sample.dtype,
        layout=latent_sample.layout,
        generator=generator,
        device=generator.device,
    )  # create on generator device for MPS compatibility

    if generator.device != latent_sample.device:
        variation_noise = variation_noise.to(latent_sample.device)

    if mask is None:
        mixed_noise = mix_noise(latent_sample, variation_noise, variation_strength, variation_method)
    else:
        mixed_noise_result = mix_noise(latent_sample, variation_noise, variation_strength, variation_method)
        mixed_noise = (mask == 1).float() * mixed_noise_result + (mask == 0).float() * latent_sample

    return mixed_noise
