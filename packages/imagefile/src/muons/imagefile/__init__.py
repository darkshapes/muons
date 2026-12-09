# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

"""Load, convert, and save image files to and from tensor state."""

from pathlib import Path
from typing import Self

import torch

__all__ = ["ImageFile"]


class ImageFile:
    """Combined image loading and saving.
    Load an image and convert it to a tensor::

    >>> from muon.imagefile import ImageFile

    >>> img = ImageFile()
    >>> img.set_image_path(input_image)
    >>> img.as_tensor(device=device.type, dtype=torch.bfloat16, normalize=False)

    Save a tensor with metadata::
    >>> with ImageFile() as saver:
    >>>     saver.image = image  # set up image
    >>>     saver.metadata = metadata  # set up metadata
    >>>     saver.save_output()
        Attributes
        `tensor`
        `image`
        `metadata`

        Properties
        :property:`image_path`

        Methods
        :meth:`single_image`
        :meth:`as_tensor`
        :meth:`set_image_path`
        :meth:`name_save_file_as`
        :meth:`save_output`
    """

    _image_path: str
    tensor: torch.Tensor
    image: torch.Tensor | None = None
    metadata: str = ""

    def __init__(self) -> None:
        """Initialize an ImageFile with a default image path."""
        self.file_format: str = "webp"
        self.extension = "." + self.file_format
        self.save_folder_path: Path = Path(__file__).resolve().parent.parent / ".output"
        self._default_path: Path = self.save_folder_path / f"image{self.extension}"
        self._image_path = ""

    def single_image(self) -> None:
        """Set absolute path to an image file, ensuring the file exists, falling back to a default image if none is provided."""
        from sys import modules as sys_modules

        if not self.image_path and "pytest" not in sys_modules:
            image_path = input("Enter the path to an image file (e.g. /home/user/image.png, C:/Users/user/Pictures/...): ")
        else:
            image_path = None
        if not image_path:
            image_path = self._default_path
        if not Path(image_path).resolve().is_file():
            raise FileNotFoundError(f"File not found: {image_path}")
        image_path = Path(image_path).resolve()
        self._image_path = image_path.as_posix()

    def as_tensor(self, dtype: torch.dtype, device: str, normalize: bool = False) -> None:
        """Convert the image file to a batched `torch.Tensor`.\n
        :param dtype: Tensor dtype.
        :param device: Target device for the tensor.
        :param normalize: Normalize tensor to [-1, 1].
        :return: Tensor of shape ``[1, 3, H, W]`` on ``device``, also stored as ``self.tensor``."""

        from numpy import array as np_array
        from PIL.Image import open as open_img

        with open_img(self._image_path).convert("RGB") as pil_image:
            numeric_image = np_array(pil_image).astype("float32") / 255.0  # HWC, 0-1
            numeric_image = numeric_image.transpose(2, 0, 1)  # CHW
            tensor = torch.from_numpy(numeric_image).unsqueeze(0).to(dtype=dtype, device=device)
            if normalize:
                tensor = tensor * 2.0 - 1.0
            self.tensor = tensor

    @property
    def image_path(self) -> str:
        """Reveal the current image path."""
        return self._image_path

    def set_image_path(self, image: str) -> None:
        """Change the current image path."""
        self._image_path = image

    def __enter__(self) -> Self:
        """Return instanced self."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Perform cleanup regardless of success or exception."""
        self._cleanup()

    def _cleanup(self) -> None:
        """Release resources held by the instance and close methods (PIL.Image)."""
        if hasattr(self.image, "close"):
            try:
                self.image.close()
            except Exception:
                pass  # ignore errors during cleanup

        self.image = None
        self.metadata = ""

    def name_save_file_as(self, extension: str | None = None, save_folder_path: Path | None = None) -> Path:
        """Construct the file name of a save file.\n
        :param extension: The extension of the file (default: ``self.extension``).
        :param save_folder_path: The folder path to save the file (default: ``self.save_folder_path``).
        :return: A `Path` with a name."""
        import os

        extension = extension or self.extension
        save_folder_path = save_folder_path or self.save_folder_path
        Path(save_folder_path).mkdir(parents=True, exist_ok=True)
        files_in_save_location = os.listdir(save_folder_path)
        file_count = sum(f.endswith(extension) for f in files_in_save_location)
        file_name = "divisor_" + str(file_count).zfill(6) + extension
        return Path(save_folder_path, file_name)

    def save_output(
        self,
        file_path_named: Path | None = None,
        tensor: torch.Tensor | None = None,
        extension: str | None = None,
        metadata: str | None = None,
    ) -> None:
        """Save a tensor to a file with metadata.\n
        :param file_path_named: The path to save the file (default: generated via ``name_save_file_as``).
        :param tensor: The tensor to save (default: ``self.image``).
        :param metadata: The information to save (default: ``self.metadata``).
        :param extension: The extension of the file (default: ``self.extension``).
        :return: None, outputs a file."""

        from PIL import Image
        from PIL.ExifTags import Base

        extension = extension or self.extension
        # Derive the encoder format from the extension so the parameter is
        # authoritative (e.g. {".webp"} -> webp), falling back to the instance default.
        self.file_format = extension.lstrip(".") if extension else self.file_format
        tensor = self.image if tensor is None else tensor
        metadata = str(self.metadata) if metadata is None else metadata
        if file_path_named is None:
            file_path_named = self.name_save_file_as(extension=extension, save_folder_path=self.save_folder_path)

        tensor = tensor.clamp(-1, 1)
        latent = tensor[0].permute(1, 2, 0)  # CHW -> HWC
        img = Image.fromarray((127.5 * (latent + 1.0)).cpu().byte().numpy())
        exif_data = Image.Exif()

        # Store metadata in ImageDescription (EXIF tag 270)
        exif_data[Base.ImageDescription] = metadata

        img.save(str(file_path_named), format=self.file_format.upper(), lossless=True, exif=exif_data)
