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

    Supplying randomness::

    >>> rng = RNGState(device="cuda")
    >>> gen = rng.spinoff_new_generator()  # fresh torch.Generator on the managed device
    >>> seed = rng.draw_seed()             # fresh seed from the internal generator

    >>> rng = RNGState(device="cuda", reproducible=True)
    >>> rng.next_seed()         # random seed drawn from the internal generator
    >>> rng.next_seed(0)        # manual seed, recorded but not yet applied
    >>> rng.global_seed()       # broadcast the seed to all torch RNGs
    >>> rng.set_device("cpu")   # change device type
    >>> rng.determinism(True)   # set deterministic algorithms

        Properties
        :property:`seed`
        :property:`generator`

        Methods
        :meth:`draw_seed` - pick a prng seed
        :meth:`next_seed` - assign seed or pick a prng seed
        :meth:`global_seed` - broadcast seed to torch devices
        :meth:`spinoff_new_generator` - make an independent torch.generator object

    Note that GPU variations subtly affect determinism. CPU will not.
    """

    def __init__(self, device: str = "cpu", initial_seed: int | None = None, reproducible: bool = False, source_library: Literal["torch", "mps"] = "torch"):
        """Initialize the random generator.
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
        """Reveal the current seed value
        :returns: Current seed, or None if not set
        """
        return self._seed

    @property
    def generator(self) -> torch.Generator:
        """The internal torch.Generator on the managed device.
        :returns: A torch.Generator on ``self.device``
        """
        return self._torch_generator

    def spinoff_new_generator(self):
        """Return a new torch.Generator on the managed device, seeded from current state.
        :returns: A torch.Generator on ``self.device``
        """
        import torch

        gen = torch.Generator(device=self.device)
        if self._seed is not None:
            gen.manual_seed(self._seed)
        return gen

    def draw_seed(self) -> int:
        """Draw a fresh seed from the internal generator.
        :returns: A fresh seed value
        """
        return self._torch_generator.seed()

    def next_seed(self, seed: int | None = None) -> int:
        """Draw or accept a seed and record it.
        :param seed: Seed value. If None, draws a random seed.
        :returns: The recorded seed value
        """
        if seed is None:
            seed = self.draw_seed()

        self._seed = seed
        return self._seed

    def global_seed(self) -> int:
        """Broadcast class seed to all torch RNG state and devices.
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
        """Set the device for torch operations.
        :param device: Device string ("cpu", "cuda", or "mps")
        """
        import torch
        from torch import Generator

        self.device = device
        self._torch_generator = None
        self._torch_generator: Generator | None = torch.Generator(device=self.device)

    def set_determinism(self, reproducible: bool) -> None:
        """Set deterministic mode for PyTorch operations.
        :param reproducible: Whether to use deterministic algorithms
        """
        import torch

        torch.set_deterministic_debug_mode(reproducible)
        torch.use_deterministic_algorithms(reproducible)
        torch.backends.cudnn.deterministic = reproducible
