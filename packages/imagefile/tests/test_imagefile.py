# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

"""Behavioural tests for muons.imagefile.ImageFile."""

import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from muons.imagefile import ImageFile  # noqa: E402


@pytest.fixture()
def source_image(tmp_path: Path) -> Path:
    arr = (torch.rand(3, 64, 96) * 255).byte().permute(1, 2, 0).numpy()
    path = tmp_path / "src.png"
    Image.fromarray(arr).save(path)
    return path


@pytest.fixture()
def tensor() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(1, 3, 64, 96) * 2.0 - 1.0


def test_set_image_path_roundtrip(source_image: Path) -> None:
    img = ImageFile()
    assert img.image_path == ""
    img.set_image_path(str(source_image))
    assert img.image_path == str(source_image)


def test_as_tensor_shape_and_range(source_image: Path) -> None:
    img = ImageFile()
    img.set_image_path(str(source_image))
    img.as_tensor(dtype=torch.float32, device="cpu", normalize=True)
    assert img.tensor.shape == (1, 3, 64, 96)
    assert img.tensor.min() >= -1.0
    assert img.tensor.max() <= 1.0


def test_as_tensor_roundtrip_preserves_pixels(source_image: Path) -> None:
    img = ImageFile()
    img.set_image_path(str(source_image))
    img.as_tensor(dtype=torch.float32, device="cpu")
    with Image.open(source_image) as ref:
        import numpy as np

        restored = (img.tensor[0].permute(1, 2, 0) * 255.0).round().byte().numpy()
        assert np.array_equal(restored, np.array(ref))


def test_save_output_writes_numbered_webp_with_metadata(tmp_path: Path, tensor: torch.Tensor) -> None:
    out_dir = tmp_path / ".output"
    with ImageFile() as saver:
        saver.save_folder_path = out_dir
        saver.intermediate_image = tensor
        saver.hyperchain = "meta-123"
        saver.save_output()

    files = list(out_dir.iterdir())
    assert [f.name for f in files] == ["divisor_000000.webp"]
    with Image.open(files[0]) as saved:
        assert saved.format == "WEBP"
        assert saved.size == (96, 64)
        assert saved.getexif()[270] == "meta-123"


def test_save_output_increments_count(tmp_path: Path, tensor: torch.Tensor) -> None:
    out_dir = tmp_path / ".output"
    for _ in range(2):
        with ImageFile() as saver:
            saver.save_folder_path = out_dir
            saver.intermediate_image = tensor
            saver.save_output()
    assert sorted(f.name for f in out_dir.iterdir()) == ["divisor_000000.webp", "divisor_000001.webp"]


def test_save_output_creates_missing_folder(tmp_path: Path, tensor: torch.Tensor) -> None:
    out_dir = tmp_path / "nested" / ".output"
    with ImageFile() as saver:
        saver.save_folder_path = out_dir
        saver.intermediate_image = tensor
        saver.save_output()
    assert (out_dir / "divisor_000000.webp").is_file()


def test_explicit_save_output_args(tmp_path: Path, tensor: torch.Tensor) -> None:
    target = tmp_path / "explicit.webp"
    saver = ImageFile()
    saver.save_output(file_path_named=target, tensor=tensor, extension={".webp"}, metadata="explicit")
    with Image.open(target) as saved:
        assert saved.format == "WEBP"
        assert saved.getexif()[270] == "explicit"


def test_context_cleanup_resets_state(tensor: torch.Tensor) -> None:
    with ImageFile() as saver:
        saver.intermediate_image = tensor
        saver.hyperchain = "x"
    assert saver.intermediate_image is None
    assert saver.hyperchain == ""


def test_saved_file_loads_back_as_tensor(tmp_path: Path, tensor: torch.Tensor) -> None:
    out_dir = tmp_path / ".output"
    with ImageFile() as saver:
        saver.save_folder_path = out_dir
        saver.intermediate_image = tensor
        saver.save_output()

    loaded = ImageFile()
    loaded.set_image_path(str(out_dir / "divisor_000000.webp"))
    loaded.as_tensor(dtype=torch.float32, device="cpu")
    assert loaded.tensor.shape == (1, 3, 64, 96)


def test_single_image_raises_for_missing_file() -> None:
    img = ImageFile()
    img.set_image_path("/nonexistent/path/image.png")
    with pytest.raises(FileNotFoundError):
        img.single_image()