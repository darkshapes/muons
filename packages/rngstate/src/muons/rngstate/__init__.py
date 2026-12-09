# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

"""Random number generation utilities with centralized control."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

__all__ = ["RNGState"]


class RNGState:
    """Centralized random number generator controller and state management.

    from muon.rngstate import RNGState

    Supplying randomness (no global side effects)::

        rng = RNGState(device="cuda")
        gen = rng.spinoff_new_generator()  # fresh torch.Generator on the managed device
        seed = rng.draw_seed()             # fresh seed from the internal generator

    Applying randomness globally (sets torch RNG state, thread count, determinism)::

        rng = RNGState(device="cuda", reproducible=True)
        rng.next_seed()         # random seed drawn from the internal generator
        rng.next_seed(0)        # manual seed, recorded but not yet applied
        rng.global_seed()       # broadcast the seed to all torch RNGs
        rng.set_device("cpu")   # change device type
        rng.determinism(True)   # set deterministic algorithms

    Note that GPU variations subtly affect determinism. CPU will not.
    """

    def __init__(self, device: str = "cpu", initial_seed: int | None = None, reproducible: bool = False, source_library: Literal["torch", "mps"] = "torch"):
        """Initialize the random generator.\n
        :param device: Device to use for torch operations ("cpu", "cuda", or "mps")
        :param initial_seed: Optional initial seed. If None, generates a random seed.
        :param reproducible: Whether to enable deterministic algorithms globally
        :param source_library: Seed source library ("torch" or "mps")
        """

        self._seed: int | None = initial_seed
        self.set_device(device)
        self._source = source_library
        self.set_determinism(reproducible)

    @property
    def seed(self) -> int | None:
        """Reveal the current seed value\n
        :returns: Current seed, or None if not set
        """
        return self._seed

    @property
    def generator(self) -> torch.Generator:
        """The internal torch.Generator on the managed device.

        Persists across calls and advances as it is used; it backs
        :meth:`draw_seed` and :meth:`next_seed`.
        :returns: A torch.Generator on ``self.device``
        """
        return self._torch_generator

    def spinoff_new_generator(self):
        """Return a new torch.Generator on the managed device, seeded from current state.

        Does not touch global RNG state or the internal generator. The spun-off
        generator advances independently, so callers that need reproducible noise
        should spin off a fresh one per use.
        :returns: A torch.Generator on ``self.device``
        """
        import torch

        gen = torch.Generator(device=self.device)
        if self._seed is not None:
            gen.manual_seed(self._seed)
        return gen

    def draw_seed(self) -> int:
        """Draw a fresh seed from the internal generator.

        Does not touch global RNG state. Use :meth:`next_seed` to apply
        a seed to all torch RNGs globally.
        :returns: A fresh seed value
        """
        return self._torch_generator.seed()

    def next_seed(self, seed: int | None = None) -> int:
        """Draw or accept a seed and record it. No global side effects.

        With no argument, draws a fresh seed from the internal generator.
        Use :meth:`global_seed` to apply the recorded seed to all torch RNGs.
        :param seed: Seed value. If None, draws a random seed.
        :returns: The recorded seed value
        """
        if seed is None:
            seed = self._torch_generator.seed()

        self._seed = seed
        return self._seed

    def global_seed(self) -> int:
        """Broadcast the seed to all torch RNG state and devices.

        Draws a fresh seed from the internal generator if none is recorded.
        Applies the seed to global torch RNG state (CPU, and CUDA/MPS when
        that is the managed device), and sets the thread count to 1.
        :returns: The seed value that was applied
        """
        import torch

        if self._seed is None:
            self._seed = self._torch_generator.seed()

        torch.set_num_threads(1)
        torch.manual_seed(self._seed)
        if "cuda" in self.device and torch.cuda.is_available():
            torch.cuda.manual_seed(self._seed)
            torch.cuda.manual_seed_all(self._seed)
        if "mps" in self.device and torch.backends.mps.is_available():
            torch.mps.manual_seed(self._seed)

        return self._seed

    def set_device(self, device: str) -> None:
        """Set the device for torch operations.\n
        :param device: Device string ("cpu", "cuda", or "mps")
        """
        import torch
        from torch import Generator

        self.device = device
        self._torch_generator = None  # Reset generator for new device
        self._torch_generator: Generator | None = torch.Generator(device=self.device)

    def set_determinism(self, reproducible: bool) -> None:
        """Set deterministic mode for PyTorch operations.\n
        :param reproducible: Whether to use deterministic algorithms (False = non-deterministic, True = deterministic)
        """
        import torch

        torch.set_deterministic_debug_mode(reproducible)
        torch.use_deterministic_algorithms(reproducible)
        torch.backends.cudnn.deterministic = reproducible
