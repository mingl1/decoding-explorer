import cv2
import numpy as np
import tifffile

from align_arrays import (
    read_aligned_plane,
    retain_multichannel_alignment,
    store_aligned_result,
)
from model.file_item import FileItem


def _matrix():
    return np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def _raw_stack():
    return np.stack(
        [
            np.arange(36, dtype=np.uint16).reshape(6, 6),
            np.arange(36, dtype=np.uint16).reshape(6, 6) + 50,
            np.arange(36, dtype=np.uint16).reshape(6, 6) + 100,
        ]
    )


def _assert_no_retained_stack(file_item):
    for value in vars(file_item).values():
        if isinstance(value, np.ndarray):
            assert value.ndim <= 2


def test_aligned_stack_is_not_retained_when_transform_is_available(tmp_path):
    reference_channel = 1
    aligned = np.zeros((3, 5, 5), dtype=np.uint16)
    aligned[0] = 1
    aligned[1] = 4
    aligned[2] = 9
    matrix = _matrix()
    raw = _raw_stack()
    image_path = tmp_path / "cycle.tif"
    tifffile.imwrite(str(image_path), raw)

    item = FileItem(path=str(image_path))
    item.shape = raw.shape
    item.metadata.reference_channel = reference_channel
    item.metadata.max_size = 6
    expected_reference = np.array(aligned[reference_channel], copy=True)

    store_aligned_result(item, aligned, matrix)

    assert item.working_image.ndim == 2
    np.testing.assert_array_equal(item.working_image, expected_reference)
    assert not np.shares_memory(item.working_image, aligned)
    np.testing.assert_array_equal(item.alignment_transform, matrix)
    _assert_no_retained_stack(item)
    del aligned
    np.testing.assert_array_equal(item.working_image, expected_reference)

    fluor_layer = 2
    recovered = read_aligned_plane(item, fluor_layer, 6)
    expected_fluor = cv2.warpAffine(raw[fluor_layer], matrix, (6, 6))
    np.testing.assert_array_equal(recovered, expected_fluor)
    from image_processing import _copy_fluorescence_plane

    from_reader = _copy_fluorescence_plane(None, item, fluor_layer, 6)
    np.testing.assert_array_equal(from_reader, expected_fluor)


def test_manual_multichannel_alignment_keeps_warped_reference_plane(tmp_path):
    raw = _raw_stack()
    matrix = _matrix()
    image_path = tmp_path / "manual_cycle.tif"
    tifffile.imwrite(str(image_path), raw)

    item = FileItem(path=str(image_path))
    item.shape = raw.shape
    item.metadata.reference_channel = 1
    item.metadata.max_size = 6

    retain_multichannel_alignment(item, raw, matrix)

    expected_reference = cv2.warpAffine(raw[1], matrix, (6, 6))
    assert item.working_image.ndim == 2
    np.testing.assert_array_equal(item.working_image, expected_reference)
    assert not np.shares_memory(item.working_image, raw)
    _assert_no_retained_stack(item)

    recovered = read_aligned_plane(item, 2, 6)
    expected_fluor = cv2.warpAffine(raw[2], matrix, (6, 6))
    np.testing.assert_array_equal(recovered, expected_fluor)
