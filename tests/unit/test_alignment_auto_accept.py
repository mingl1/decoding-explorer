import numpy as np
from PyQt6.QtWidgets import QDialog

from align_arrays import alignment_meets_auto_accept, lowest_tile_ncc
from model.status_enum import FileStatus
from view.decoding_workflow_panel import DecodingWorkflowPanel
from viewmodel.metadata_vm import MetadataVM


def test_lowest_tile_ncc_uses_the_worst_tile():
    tiles = [
        (None, 0, 0, 1, 0, 0, 0.91),
        (None, 0, 0, 1, 0, 0, 0.62),
        (None, 0, 0, 1, 0, 0, 0.88),
    ]
    assert lowest_tile_ncc(tiles) == 0.62


def test_lowest_tile_ncc_is_zero_when_a_cycle_has_no_scores():
    assert lowest_tile_ncc([]) == 0.0
    assert lowest_tile_ncc([None]) == 0.0


def test_auto_accept_requires_every_cycle():
    assert alignment_meets_auto_accept([0.80, 0.70, 0.91], 0.70, 3)
    assert not alignment_meets_auto_accept([0.80, 0.69, 0.91], 0.70, 3)
    assert not alignment_meets_auto_accept([0.90], 0.70, 2)
    assert not alignment_meets_auto_accept([0.90, 0.91], None, 2)
    assert not alignment_meets_auto_accept([], 0.70, 0)


def test_auto_accept_checkbox_starts_off(qapp):
    panel = DecodingWorkflowPanel(None, MetadataVM())
    assert not panel.auto_accept_alignment_checkbox.isChecked()
    assert not panel.auto_accept_ncc_input.isEnabled()
    assert panel.auto_accept_ncc_input.value() == 0.70
    panel.auto_accept_alignment_checkbox.setChecked(True)
    assert panel.auto_accept_ncc_input.isEnabled()


def test_alignment_complete_skips_preview_when_every_cycle_clears_threshold(
    mock_file_manager_vm, mock_file_items, mocker
):
    vm = mock_file_manager_vm
    ref_item, cy1_item, cy2_item = mock_file_items[:3]
    vm.files[cy1_item.path] = cy1_item
    vm.files[cy2_item.path] = cy2_item
    vm.reference_item = ref_item
    vm._auto_accept_ncc = 0.70
    vm.register_thread = mocker.Mock(
        cycle_min_ncc=[0.81, 0.70],
        tile_alignments=None,
    )
    aligned = [
        np.full((2, 8, 8), 4, dtype=np.uint16),
        np.full((2, 8, 8), 5, dtype=np.uint16),
    ]
    dialog = mocker.patch("viewmodel.file_manager_vm.AlignmentPreviewDialog")
    mocker.patch.object(
        vm, "_get_brightfield_image", return_value=np.zeros((8, 8), dtype=np.uint16)
    )

    vm._on_alignment_complete(aligned, [cy1_item, cy2_item])

    dialog.assert_not_called()
    assert vm.files[cy1_item.path].status == FileStatus.AUTO_ALIGNED
    np.testing.assert_array_equal(vm.files[cy2_item.path].working_image, aligned[1])


def test_alignment_complete_opens_preview_when_one_cycle_is_low(
    mock_file_manager_vm, mock_file_items, mocker
):
    vm = mock_file_manager_vm
    ref_item, cy1_item, cy2_item = mock_file_items[:3]
    vm.files[cy1_item.path] = cy1_item
    vm.files[cy2_item.path] = cy2_item
    vm.reference_item = ref_item
    vm._auto_accept_ncc = 0.70
    vm.register_thread = mocker.Mock(cycle_min_ncc=[0.90, 0.40], tile_alignments=None)
    dialog = mocker.Mock()
    dialog.exec.return_value = QDialog.DialogCode.Rejected
    mocker.patch("viewmodel.file_manager_vm.AlignmentPreviewDialog", return_value=dialog)
    mocker.patch.object(
        vm, "_get_brightfield_image", return_value=np.zeros((8, 8), dtype=np.uint16)
    )

    vm._on_alignment_complete(
        [
            np.zeros((2, 8, 8), dtype=np.uint16),
            np.zeros((2, 8, 8), dtype=np.uint16),
        ],
        [cy1_item, cy2_item],
    )

    dialog.exec.assert_called_once()
    assert vm.files[cy1_item.path].status == FileStatus.RAW
