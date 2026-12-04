from unittest.mock import patch


class TestMetadataView:
    """Unit tests for the MetadataView."""

    def test_on_metadata_corrected_updates_max_size_input(self, qapp, tmp_tiff_path):
        """on_metadata_corrected should update max_size_input with corrected value."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        view.max_size_input.setText("10000")

        corrected_values = {"max_size": 512}
        view.on_metadata_corrected(corrected_values)

        assert view.max_size_input.text() == "512"

    def test_on_metadata_corrected_handles_empty_values(self, qapp):
        """on_metadata_corrected should handle empty corrected values."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        original_text = view.max_size_input.text()
        view.on_metadata_corrected({})

        assert view.max_size_input.text() == original_text

    def test_on_metadata_corrected_ignores_other_keys(self, qapp):
        """on_metadata_corrected should ignore keys other than max_size."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        view.max_size_input.setText("10000")

        corrected_values = {"other_key": 512}
        view.on_metadata_corrected(corrected_values)

        assert view.max_size_input.text() == "10000"

    def test_text_input_saves_to_file_item_on_change(self, qapp, tmp_tiff_path):
        """Changing text input should save to FileItem immediately."""
        from model.file_item import FileItem
        from model.status_enum import FileStatus
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        file_path = tmp_tiff_path()
        item = FileItem(path=file_path, status=FileStatus.RAW)
        item.shape = (1, 512, 512)
        item.original_shape = (1, 512, 512)
        item.dtype = "uint16"
        vm.selected_files = [item]

        view.prefix_input.setText("test_prefix")

        assert item.metadata.prefix == "test_prefix"

    def test_max_size_input_saves_to_file_item_on_change(self, qapp, tmp_tiff_path):
        """Changing max_size_input should save to FileItem immediately (using max_viable_size)."""
        from model.file_item import FileItem
        from model.status_enum import FileStatus
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        file_path = tmp_tiff_path()
        item = FileItem(path=file_path, status=FileStatus.RAW)
        item.shape = (1, 512, 512)
        item.original_shape = (1, 512, 512)
        item.dtype = "uint16"
        vm.selected_files = [item]

        view.max_size_input.setText("1024")

        assert item.metadata.max_size == 512
        assert item.shape == (1, 512, 512)

    def test_max_size_change_updates_shape(self, qapp, tmp_tiff_path, mocker):
        """Changing max_size should update shape and emit shape update signal."""
        from model.file_item import FileItem
        from model.status_enum import FileStatus
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        file_path = tmp_tiff_path()
        item = FileItem(path=file_path, status=FileStatus.RAW)
        item.shape = (1, 512, 512)
        item.original_shape = (1, 512, 512)
        item.dtype = "uint16"
        vm.selected_files = [item]

        with patch.object(vm, "file_shape_update_sig") as mock_sig:
            view.max_size_input.setText("256")

            assert item.metadata.max_size == 256
            assert item.shape == (1, 256, 256)
            mock_sig.emit.assert_called_once_with([item])

    def test_max_size_larger_than_original_uses_original(
        self, qapp, tmp_tiff_path, mocker
    ):
        """When max_size is larger than original, should use original dimensions."""
        from model.file_item import FileItem
        from model.status_enum import FileStatus
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        file_path = tmp_tiff_path()
        item = FileItem(path=file_path, status=FileStatus.RAW)
        item.shape = (1, 512, 512)
        item.original_shape = (1, 512, 512)
        item.dtype = "uint16"
        vm.selected_files = [item]

        with patch.object(vm, "file_shape_update_sig") as mock_sig:
            view.max_size_input.setText("10000")

            assert item.metadata.max_size == 512
            assert item.shape == (1, 512, 512)
            mock_sig.emit.assert_called_once_with([item])

    def test_metadata_section_toggle_hides_content_on_click(self, qapp):
        """Clicking on Metadata section title should hide its content widgets."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        assert view.prefix_input.isVisible()

        view._toggle_section("metadata")
        assert not view.prefix_input.isVisible()

    def test_metadata_section_toggle_shows_content_on_second_click(self, qapp):
        """Clicking on Metadata section title twice should show content again."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        view._toggle_section("metadata")
        view._toggle_section("metadata")
        assert view.prefix_input.isVisible()

    def test_align_arrays_section_toggle_hides_content(self, qapp):
        """Clicking on Align Arrays section title should hide its content widgets."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        assert view.num_tiles_input.isVisible()

        view._toggle_section("align_arrays")
        assert not view.num_tiles_input.isVisible()

    def test_bead_generation_section_toggle_hides_content(self, qapp):
        """Clicking on Bead Generation section title should hide its content widgets."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        assert view.generate_beads_btn.isVisible()
        assert view.export_btn.isVisible()
        assert view.upload_protein_key_btn.text() == "Upload Protein Key (optional)"
        assert (
            view.protein_key_files_label.text()
            == "Not required to generate beads. Used only for protein counts."
        )
        assert view.upload_protein_key_btn.isVisible()

        view._toggle_section("bead_generation")
        assert not view.generate_beads_btn.isVisible()
        assert view.export_btn.isVisible()
        assert view.upload_protein_key_btn.isVisible()

    def test_statistics_section_toggle_hides_content(self, qapp):
        """Clicking on Statistics section title should hide its content widgets."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        assert view.statistics_tabs.isVisible()
        assert view.export_btn.isVisible()
        assert view.total_beads_label.isVisible()
        assert view.upload_protein_key_btn.isVisible()

        view._toggle_section("statistics")
        assert not view.statistics_tabs.isVisible()
        assert not view.export_btn.isVisible()
        assert not view.upload_protein_key_btn.isVisible()

    def test_all_sections_can_be_toggled_independently(self, qapp):
        """Each section should be toggleable independently of others."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        view._toggle_section("metadata")
        view._toggle_section("bead_generation")

        assert not view.prefix_input.isVisible()
        assert not view.generate_beads_btn.isVisible()
        assert view.num_tiles_input.isVisible()
        assert view.statistics_tabs.isVisible()

    def test_metadata_section_toggle_hides_labels_and_inputs(self, qapp):
        """Clicking Metadata section should hide both labels and input widgets."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        assert view.prefix_label.isVisible()
        assert view.prefix_input.isVisible()

        view._toggle_section("metadata")

        assert not view.prefix_label.isVisible()
        assert not view.prefix_input.isVisible()

    def test_align_arrays_section_toggle_hides_labels_and_inputs(self, qapp):
        """Clicking Align Arrays section should hide both labels and input widgets."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        assert view.num_tiles_label.isVisible()
        assert view.num_tiles_input.isVisible()

        view._toggle_section("align_arrays")

        assert not view.num_tiles_label.isVisible()
        assert not view.num_tiles_input.isVisible()

    def test_collapse_processing_sections_closes_metadata_align_bead_gen(self, qapp):
        """collapse_processing_sections should hide metadata, align_arrays, and bead_generation sections."""
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        assert view.prefix_input.isVisible()
        assert view.num_tiles_input.isVisible()
        assert view.generate_beads_btn.isVisible()

        view.collapse_processing_sections()

        assert not view.prefix_input.isVisible()
        assert not view.num_tiles_input.isVisible()
        assert not view.generate_beads_btn.isVisible()
        assert view.total_beads_label.isVisible()

    def test_set_ensemble_sweep_stats_updates_preview_labels(self, qapp):
        import pandas as pd

        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        stats_df = pd.DataFrame(
            [
                {
                    "ratio": 1.0,
                    "valid_pct": 25.0,
                    "invalid_pct": 10.0,
                    "filtered_pct": 65.0,
                },
                {
                    "ratio": 1.05,
                    "valid_pct": 30.0,
                    "invalid_pct": 8.0,
                    "filtered_pct": 62.0,
                },
            ]
        )
        view.set_ensemble_sweep_stats(stats_df, selected_ratio=1.05, applied_ratio=1.0)

        assert view.ensemble_selected_ratio_label.text() == "Selected Ratio: 1.05"
        assert view.ensemble_valid_pct_label.text() == "Preview Valid: 30.00%"
        assert view.ensemble_invalid_pct_label.text() == "Preview Invalid: 8.00%"
        assert view.ensemble_filtered_pct_label.text() == "Preview Filtered: 62.00%"
        assert view.ensemble_applied_ratio_label.text() == "Applied Ratio: 1.00"

    def test_statistics_tabs_include_summary_only(self, qapp):
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        assert view.statistics_tabs.count() == 1
        assert view.statistics_tabs.tabText(0) == "Summary"

    def test_lower_invalid_button_emits_signal(self, qapp):
        import pandas as pd

        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.set_ensemble_sweep_stats(
            pd.DataFrame(
                [
                    {
                        "ratio": 1.0,
                        "valid_pct": 10.0,
                        "invalid_pct": 20.0,
                        "filtered_pct": 70.0,
                    }
                ]
            )
        )

        emitted = []
        view.lower_invalid_sig.connect(lambda: emitted.append(True))
        view.lower_invalid_btn.click()

        assert emitted == [True]

    def test_lower_filter_button_emits_signal(self, qapp):
        import pandas as pd

        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.set_ensemble_sweep_stats(
            pd.DataFrame(
                [
                    {
                        "ratio": 1.0,
                        "valid_pct": 10.0,
                        "invalid_pct": 20.0,
                        "filtered_pct": 70.0,
                    }
                ]
            )
        )

        emitted = []
        view.lower_filter_sig.connect(lambda: emitted.append(True))
        view.lower_filter_btn.click()

        assert emitted == [True]

    def test_bead_generation_advanced_defaults(self, qapp):
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        assert not view.use_stardist_bead_centers_checkbox.isChecked()
        assert view.area_multiplier_input.text() == "1.8"
        assert view.area_multiplier_input.isEnabled()

    def test_bead_generation_advanced_toggle_enables_area_multiplier(self, qapp):
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        view.use_stardist_bead_centers_checkbox.setChecked(True)
        assert not view.area_multiplier_input.isEnabled()

        view.use_stardist_bead_centers_checkbox.setChecked(False)
        assert view.area_multiplier_input.isEnabled()

    def test_tiles_input_state_follows_fluorescent_stardist_controls(self, qapp):
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        assert view.stardist_num_tiles_input.isEnabled() is False

        view.stardist_guess_tiles_checkbox.setChecked(False)
        assert view.stardist_num_tiles_input.isEnabled()

        view.use_stardist_checkbox.setChecked(False)
        assert not view.stardist_num_tiles_input.isEnabled()
        assert not view.use_stardist_bead_centers_checkbox.isEnabled()
        assert view.area_multiplier_input.isEnabled()

    def test_get_stardist_settings_includes_bead_centers_and_area_multiplier(
        self, qapp
    ):
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        view.stardist_guess_tiles_checkbox.setChecked(False)
        view.stardist_num_tiles_input.setText("4")
        view.use_stardist_bead_centers_checkbox.setChecked(True)
        view.area_multiplier_input.setText("2.2")
        settings = view.get_stardist_settings()

        assert settings["n_tiles"] == 4
        assert settings["use_stardist_bead_centers"] is True
        assert settings["area_multiplier"] == 2.2

    def test_get_stardist_settings_area_multiplier_falls_back_on_invalid(self, qapp):
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        view.area_multiplier_input.setText("-1")
        settings = view.get_stardist_settings()
        assert settings["area_multiplier"] == 1.8

    def test_remove_ensemble_button_emits_signal(self, qapp):
        import pandas as pd

        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)
        view.show()

        stats_df = pd.DataFrame(
            [
                {
                    "ratio": 1.0,
                    "valid_pct": 25.0,
                    "invalid_pct": 10.0,
                    "filtered_pct": 65.0,
                },
                {
                    "ratio": 1.05,
                    "valid_pct": 30.0,
                    "invalid_pct": 8.0,
                    "filtered_pct": 62.0,
                },
            ]
        )
        view.set_ensemble_sweep_stats(stats_df, selected_ratio=1.05, applied_ratio=1.0)

        emitted = []
        view.remove_ensemble_sig.connect(lambda: emitted.append(True))
        view.remove_ensemble_btn.click()

        assert emitted == [True]

    def test_max_size_change_auto_updates_num_tiles_and_overlap(
        self, qapp, tmp_tiff_path
    ):
        from model.file_item import FileItem
        from model.status_enum import FileStatus
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        file_path = tmp_tiff_path()
        item = FileItem(path=file_path, status=FileStatus.RAW)
        item.shape = (1, 10000, 10000)
        item.original_shape = (1, 10000, 10000)
        item.dtype = "uint16"
        vm.selected_files = [item]

        view.max_size_input.setText("5000")

        assert item.metadata.num_tiles == 5
        assert item.metadata.overlap == 250
        assert view.num_tiles_input.text() == "5"
        assert view.overlap_input.text() == "250"

    def test_num_tiles_manual_change_calculates_overlap(self, qapp, tmp_tiff_path):
        from model.file_item import FileItem
        from model.status_enum import FileStatus
        from view.decoding_workflow_panel import DecodingWorkflowPanel
        from viewmodel.metadata_vm import MetadataVM

        vm = MetadataVM()
        view = DecodingWorkflowPanel(None, vm=vm)

        file_path = tmp_tiff_path()
        item = FileItem(path=file_path, status=FileStatus.RAW)
        item.shape = (1, 5000, 5000)
        item.original_shape = (1, 5000, 5000)
        item.dtype = "uint16"
        vm.selected_files = [item]

        view.max_size_input.setText("2000")
        assert item.metadata.num_tiles == 2
        assert item.metadata.overlap == 250

        view.num_tiles_input.setText("5")
        assert item.metadata.num_tiles == 5
        assert item.metadata.overlap == 100
        assert view.overlap_input.text() == "100"
