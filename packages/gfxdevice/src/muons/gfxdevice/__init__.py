# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

# pylint: disable=import-outside-toplevel

from __future__ import annotations

from typing import Literal

import torch

__all__ = ["GFXdevice"]


class GFXdevice:
    """
    Detects the best available Torch device (CUDA → MPS → CPU).

    from muon.gfxdevice import GFXdevice

    Will also pick compatible dtypes::

    >>> gfx = GFXdevice()
    >>> gfx.device # `device(type='cuda')`
    >>> gfx.dtype # `torch.float16`
    >>> gfx.sync
    >>> gfx.empty_cache

    Properties
        :property:`auto` - return allocated `torch.device`
        :property:`precision` - return reserved `torch.float`
        :property:`empty_cache` - clear allocated device cache
        :property:`sync` - sync allocated device
        :property:`device` - get current device

        :method:`set_device` - force device assignment
    """

    _PREFERENCE: tuple[tuple[bool, Literal["cuda"]], tuple[bool, Literal["mps"]], tuple[bool, Literal["cpu"]]] = (
        (torch.cuda.is_available(), "cuda"),
        (torch.backends.mps.is_available(), "mps"),
        (True, "cpu"),  # always fallback to CPU
    )

    def __init__(self, full_precision: bool = False, device: str | None = None) -> None:
        """Resolve the device once; store as a private attribute
        :param full_precision: whether to use full precision (float32) instead"""

        self.full_precision = full_precision
        if device is not None:
            self._device = torch.device(device)
        for available, name in self._PREFERENCE:
            if available:
                self._device: torch.device = torch.device(name)
                break

    @property
    def auto(self) -> torch.device:
        """Return the selected torch device (e.g. ``torch.device('cuda')``)."""
        return self._device

    @property
    def precision(self) -> torch.dtype:
        """Retrieve a compatible datatype precision for the device
        :param full_precision: whether to use full precision (float32) instead
        :returns: A sensible default dtype for the selected device
        """
        if self.full_precision:
            return torch.float32
        if self._device.type == "cuda":
            return torch.float16
        if self._device.type == "mps":
            return torch.bfloat16

    @property
    def sync(self) -> None:
        """Synchronise the current device."""
        device_type = getattr(torch, self._device.type)
        device_type.synchronize()

    @property
    def empty_cache(self) -> None:
        """Clear the device cache and run garbage collection."""
        import gc

        device_type = getattr(torch, self._device.type)
        device_type.synchronize()
        gc.collect()

    @property
    def device(self) -> torch.device:
        """Get the current torch device (e.g. ``torch.device``)"""
        return self._device

    def set_device(self, device: str) -> torch.device:
        self._device = torch.device(device)
        return self._device
