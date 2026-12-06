from types import SimpleNamespace

import numpy as np
import pandas as pd

import image_processing
from model.file_item import MetaData


def _build_tifs(max_size=50, channels=3, cycles=2):
    out = []
    for _ in range(cycles):
        img = np.zeros((channels, max_size, max_size), dtype=np.uint16)
        md = MetaData(max_size=max_size, reference_channel=0)
        out.append((img, SimpleNamespace(metadata=md)))
    return out


def test_process_beads_uses_notebook_stardist_path(monkeypatch):
    calls = {}
    tifs = _build_tifs(max_size=50, channels=3, cycles=2)
    brightfield = np.zeros((50, 50), dtype=np.uint16)

    def fail_get_excel(*args, **kwargs):
        raise AssertionError("get_excel should not be used in use_stardist=True mode")

    def fake_beadfinding(
        brightfield,
        num_tiles=10,
        px_overlap=100,
        workers=10,
        area_multiplier=1.8,
        is_running_callback=None,
        progress_units_callback=None,
        progress_callback=None,
    ):
        calls["beadfinding"] = {
            "num_tiles": num_tiles,
            "px_overlap": px_overlap,
            "workers": workers,
            "area_multiplier": area_multiplier,
            "has_running_callback": is_running_callback is not None,
            "has_progress_units_callback": progress_units_callback is not None,
            "has_progress_callback": progress_callback is not None,
        }
        return np.array([[20, 20], [30, 30]], dtype=np.float32)

    def fake_load_custom_model(model_dir):
        calls["model_dir"] = model_dir
        return object()

    def fake_get_labels_from_cycles_with_prob(
        cycles,
        metadata_list,
        max_size,
        model,
        block_size=700,
        prob_thresh=0.1,
        n_tiles=1,
        nms_thresh=0.1,
        progress_callback=None,
    ):
        calls["labels"] = {
            "max_size": max_size,
            "block_size": block_size,
            "prob_thresh": prob_thresh,
            "n_tiles": n_tiles,
            "nms_thresh": nms_thresh,
            "num_cycles": len(cycles),
        }
        out = []
        for _ in cycles:
            layer0 = {
                "lbl": np.ones((50, 50), dtype=np.int32),
                "prob_lut": np.array([0.0, 0.8], dtype=np.float32),
            }
            layer1 = {
                "lbl": np.ones((50, 50), dtype=np.int32),
                "prob_lut": np.array([0.0, 0.7], dtype=np.float32),
            }
            out.append([layer0, layer1])
        return out

    def fake_assign(bead_df, cycle_labels, **kwargs):
        calls["assign"] = kwargs
        out = bead_df.copy()
        out["cy0_0"] = np.array([1, 0], dtype=np.int32)
        out["cy0_1"] = np.array([0, 1], dtype=np.int32)
        out["cy1_0"] = np.array([0, 1], dtype=np.int32)
        out["cy1_1"] = np.array([1, 0], dtype=np.int32)
        out["cy0_0_prob"] = np.array([0.9, 0.0], dtype=np.float32)
        out["cy0_1_prob"] = np.array([0.0, 0.8], dtype=np.float32)
        out["cy1_0_prob"] = np.array([0.0, 0.7], dtype=np.float32)
        out["cy1_1_prob"] = np.array([0.85, 0.0], dtype=np.float32)
        return out

    def fake_enforce(df, **kwargs):
        calls["enforce"] = kwargs
        return df

    def fake_resolve(df, num_cycles, num_layers, invalid_value=255):
        return pd.DataFrame({"x": df["x"], "y": df["y"], "cy0": [0, 1], "cy1": [1, 0]})

    def fake_compute_cache(
        bead_df,
        cycles,
        metadata_list,
        max_size,
        min_assigned_value=0.1,
        border_erosion=0,
    ):
        calls["cache"] = {
            "max_size": max_size,
            "min_assigned_value": min_assigned_value,
            "num_cycles": len(cycles),
        }
        return {"cached": True}

    def fake_sweep_stats(pre_ensemble_beads, ensemble_cache, start, end, step):
        calls["sweep"] = {"start": start, "end": end, "step": step}
        return pd.DataFrame(
            [
                {
                    "ratio": 1.0,
                    "valid_pct": 20.0,
                    "invalid_pct": 10.0,
                    "filtered_pct": 70.0,
                    "invalid_count": 1,
                    "filtered_count": 1,
                },
                {
                    "ratio": 1.05,
                    "valid_pct": 21.0,
                    "invalid_pct": 9.0,
                    "filtered_pct": 70.0,
                    "invalid_count": 1,
                    "filtered_count": 1,
                },
            ]
        )

    def fake_build_ensembled(pre_ensemble_beads, ensemble_cache, ratio):
        calls["applied_ratio"] = ratio
        return pd.DataFrame(
            {
                "x": pre_ensemble_beads["x"],
                "y": pre_ensemble_beads["y"],
                "cy0": [3, 4],
                "cy1": [5, 6],
            }
        )

    monkeypatch.setattr(image_processing, "get_excel", fail_get_excel)
    monkeypatch.setattr(image_processing, "beadfinding", fake_beadfinding)
    monkeypatch.setattr(image_processing, "load_custom_model", fake_load_custom_model)
    def fake_label_and_assign(
        bead_df,
        plane_readers,
        metadata_list,
        max_size,
        model,
        block_size=700,
        prob_thresh=0.1,
        n_tiles=1,
        nms_thresh=0.1,
        progress_units_callback=None,
        progress_callback=None,
        **kwargs,
    ):
        label_kwargs = {
            "block_size": block_size,
            "prob_thresh": prob_thresh,
            "n_tiles": n_tiles,
            "nms_thresh": nms_thresh,
            "progress_callback": progress_callback,
        }
        if (
            "progress_units_callback"
            in fake_get_labels_from_cycles_with_prob.__code__.co_varnames
        ):
            label_kwargs["progress_units_callback"] = progress_units_callback
        fake_get_labels_from_cycles_with_prob(
            plane_readers,
            metadata_list,
            max_size,
            model,
            **label_kwargs,
        )
        return fake_assign(bead_df, None)

    monkeypatch.setattr(
        image_processing,
        "label_and_assign_fluorescence",
        fake_label_and_assign,
    )
    monkeypatch.setattr(
        image_processing, "enforce_single_layer_per_cycle", fake_enforce
    )
    monkeypatch.setattr(image_processing, "resolve_layers_to_cycles", fake_resolve)
    monkeypatch.setattr(
        image_processing, "_compute_voronoi_ensemble_cache", fake_compute_cache
    )
    monkeypatch.setattr(
        image_processing, "compute_ensemble_sweep_stats", fake_sweep_stats
    )
    monkeypatch.setattr(
        image_processing, "build_ensembled_beads_from_cache", fake_build_ensembled
    )

    results = image_processing.process_beads(
        brightfield=brightfield,
        tifs=tifs,
        max_size=50,
        signal_to_noise_cutoff=0.1,
        use_stardist=True,
        model_name="model_5_400epoch",
        area_multiplier=2.4,
    )

    assert results is not None
    assert set(results.keys()) >= {
        "beads",
        "post_resolution_beads",
        "pre_ensemble_beads",
        "ensemble_cache",
        "ensemble_sweep_stats",
        "ensemble_ratio_applied",
        "cycles",
        "labeled_image",
    }
    assert set(results["beads"].columns) == {"x", "y", "cy0", "cy1"}
    assert results["beads"].equals(results["post_resolution_beads"])
    assert set(results["pre_ensemble_beads"].columns) == {"x", "y", "cy0", "cy1"}
    np.testing.assert_allclose(
        results["stardist_calls"]["cy0_confidence"], [0.9, 0.8]
    )
    assert results["stardist_calls"]["cy0"].tolist() == [0, 1]
    assert results["stardist_calls"]["cy1"].tolist() == [1, 0]
    assert results["voronoi_calls"] is None
    assert isinstance(results["ensemble_sweep_stats"], pd.DataFrame)
    assert calls["cache"]["min_assigned_value"] == 0.1
    assert calls["sweep"] == {"start": 1.0, "end": 1.5, "step": 0.05}
    assert calls["applied_ratio"] == 1.0
    assert results["cycles"] == {}
    assert calls["beadfinding"]["num_tiles"] == 10
    assert calls["beadfinding"]["px_overlap"] == 100
    assert calls["beadfinding"]["workers"] == 10
    assert calls["beadfinding"]["area_multiplier"] == 2.4
    assert calls["beadfinding"]["has_running_callback"] is True
    assert calls["beadfinding"]["has_progress_units_callback"] is False
    assert calls["beadfinding"]["has_progress_callback"] is True
    assert calls["labels"]["prob_thresh"] == 0.1
    assert calls["labels"]["nms_thresh"] == 0.1
    assert calls["labels"]["n_tiles"] == 0
    assert calls["labels"]["block_size"] == 700
    assert "assets/model_5_400epoch" in calls["model_dir"].replace("\\", "/")


def test_process_beads_off_mode_delegates_to_legacy_get_excel(monkeypatch):
    calls = {}
    tifs = _build_tifs(max_size=32, channels=3, cycles=2)
    brightfield = np.zeros((32, 32), dtype=np.uint16)

    legacy_df = pd.DataFrame({"x": [12.0], "y": [13.0], "cy0": [1], "cy1": [2]})
    post_df = pd.DataFrame({"x": [12.0], "y": [13.0], "cy0": [1], "cy1": [2]})

    def fake_beadfinding(
        brightfield,
        num_tiles=10,
        px_overlap=100,
        workers=10,
        area_multiplier=1.8,
        is_running_callback=None,
        progress_units_callback=None,
        progress_callback=None,
    ):
        calls["area_multiplier"] = area_multiplier
        return np.array([[12, 13]], dtype=np.uint16)

    def fake_get_excel(
        beads,
        signal_to_noise_cutoff,
        tifs,
        max_size,
        layer_threshold_dict=None,
        progress_callback=None,
        is_running_callback=None,
        roi_coords=None,
        n_workers=10,
        radius=2,
        use_stardist=False,
        model_name="model_5_400epoch",
    ):
        calls["get_excel"] = {"use_stardist": use_stardist, "model_name": model_name}
        return legacy_df.copy(), post_df.copy()

    def fail_notebook_path(*args, **kwargs):
        raise AssertionError("Notebook path should not run in use_stardist=False mode")

    monkeypatch.setattr(image_processing, "beadfinding", fake_beadfinding)
    monkeypatch.setattr(image_processing, "get_excel", fake_get_excel)
    monkeypatch.setattr(
        image_processing, "_process_beads_notebook_stardist", fail_notebook_path
    )

    results = image_processing.process_beads(
        brightfield=brightfield,
        tifs=tifs,
        max_size=32,
        signal_to_noise_cutoff=0.1,
        use_stardist=False,
        model_name="model_5_400epoch",
        area_multiplier=2.6,
    )

    assert results is not None
    assert calls["get_excel"]["use_stardist"] is False
    assert calls["area_multiplier"] == 2.6
    assert results["beads"].equals(legacy_df)
    assert results["post_resolution_beads"].equals(post_df)
    assert set(results["cycles"].keys()) == {"cy0", "cy1"}


def test_process_beads_stardist_forwards_custom_ensemble_sweep(monkeypatch):
    calls = {}
    tifs = _build_tifs(max_size=24, channels=3, cycles=2)
    brightfield = np.zeros((24, 24), dtype=np.uint16)

    def fake_notebook_stardist(
        brightfield,
        tifs,
        max_size,
        model_name,
        update_progress,
        is_running,
        progress_units_callback=None,
        stardist_use_guess_tiles=True,
        stardist_n_tiles=1,
        use_stardist_bead_centers=False,
        area_multiplier=1.8,
        ensemble_ratio_start=1.0,
        ensemble_ratio_end=1.5,
        ensemble_ratio_step=0.05,
        min_cell_probability=0.0,
        voronoi_min_intensity=0.0,
    ):
        calls["center_mode"] = {
            "use_stardist_bead_centers": use_stardist_bead_centers,
            "area_multiplier": area_multiplier,
        }
        calls["sweep"] = {
            "start": ensemble_ratio_start,
            "end": ensemble_ratio_end,
            "step": ensemble_ratio_step,
        }
        calls["dropout"] = {
            "min_cell_probability": min_cell_probability,
            "voronoi_min_intensity": voronoi_min_intensity,
        }
        return {
            "beads": pd.DataFrame({"x": [1.0], "y": [1.0], "cy0": [0], "cy1": [1]}),
            "post_resolution_beads": pd.DataFrame(
                {"x": [1.0], "y": [1.0], "cy0": [0], "cy1": [1]}
            ),
            "pre_ensemble_beads": pd.DataFrame(
                {"x": [1.0], "y": [1.0], "cy0": [0], "cy1": [1]}
            ),
            "ensemble_cache": {"cached": True},
            "ensemble_sweep_stats": pd.DataFrame(
                [
                    {
                        "ratio": 1.2,
                        "valid_pct": 10.0,
                        "invalid_pct": 20.0,
                        "filtered_pct": 70.0,
                    }
                ]
            ),
            "ensemble_ratio_applied": 1.2,
            "cycles": {"cy0": tifs[0][0], "cy1": tifs[1][0]},
            "labeled_image": np.zeros((24, 24), dtype=np.uint16),
        }

    monkeypatch.setattr(
        image_processing, "_process_beads_notebook_stardist", fake_notebook_stardist
    )

    results = image_processing.process_beads(
        brightfield=brightfield,
        tifs=tifs,
        max_size=24,
        signal_to_noise_cutoff=0.1,
        use_stardist=True,
        use_stardist_bead_centers=True,
        area_multiplier=2.7,
        ensemble_ratio_start=1.2,
        ensemble_ratio_end=1.6,
        ensemble_ratio_step=0.1,
        min_cell_probability=0.25,
        voronoi_min_intensity=12.0,
    )

    assert results is not None
    assert calls["center_mode"] == {
        "use_stardist_bead_centers": True,
        "area_multiplier": 2.7,
    }
    assert calls["sweep"] == {"start": 1.2, "end": 1.6, "step": 0.1}
    assert calls["dropout"] == {
        "min_cell_probability": 0.25,
        "voronoi_min_intensity": 12.0,
    }


def test_process_beads_stardist_bead_centers_uses_stardist_detector(monkeypatch):
    calls = {}
    tifs = _build_tifs(max_size=40, channels=3, cycles=2)
    brightfield = np.zeros((40, 40), dtype=np.uint16)

    def fail_beadfinding(*args, **kwargs):
        raise AssertionError(
            "Legacy beadfinding should not run in center StarDist mode"
        )

    def fake_load_custom_model(model_dir):
        return object()

    def fake_detect_bead_centers_with_stardist(
        brightfield,
        model,
        max_size,
        n_tiles,
        update_progress,
        progress_units_callback=None,
    ):
        calls["detect"] = {"max_size": max_size, "n_tiles": n_tiles}
        return np.array([[20, 20], [25, 25]], dtype=np.float32)

    def fake_get_labels_from_cycles_with_prob(
        cycles,
        metadata_list,
        max_size,
        model,
        block_size=700,
        prob_thresh=0.1,
        n_tiles=1,
        nms_thresh=0.1,
        progress_callback=None,
    ):
        out = []
        for _ in cycles:
            out.append(
                [
                    {
                        "lbl": np.ones((40, 40), dtype=np.int32),
                        "prob_lut": np.array([0.0, 0.8], dtype=np.float32),
                    },
                    {
                        "lbl": np.ones((40, 40), dtype=np.int32),
                        "prob_lut": np.array([0.0, 0.7], dtype=np.float32),
                    },
                ]
            )
        return out

    def fake_assign(bead_df, cycle_labels, **kwargs):
        out = bead_df.copy()
        out["cy0_0"] = np.array([1, 0], dtype=np.int32)
        out["cy0_1"] = np.array([0, 1], dtype=np.int32)
        out["cy1_0"] = np.array([0, 1], dtype=np.int32)
        out["cy1_1"] = np.array([1, 0], dtype=np.int32)
        out["cy0_0_prob"] = np.array([0.9, 0.0], dtype=np.float32)
        out["cy0_1_prob"] = np.array([0.0, 0.8], dtype=np.float32)
        out["cy1_0_prob"] = np.array([0.0, 0.7], dtype=np.float32)
        out["cy1_1_prob"] = np.array([0.85, 0.0], dtype=np.float32)
        return out

    def fake_enforce(df, **kwargs):
        return df

    def fake_resolve(df, num_cycles, num_layers, invalid_value=255):
        return pd.DataFrame({"x": df["x"], "y": df["y"], "cy0": [0, 1], "cy1": [1, 0]})

    def fake_compute_cache(
        bead_df,
        cycles,
        metadata_list,
        max_size,
        min_assigned_value=0.1,
        border_erosion=0,
        progress_units_callback=None,
    ):
        return {"cached": True}

    def fake_sweep_stats(
        pre_ensemble_beads,
        ensemble_cache,
        start,
        end,
        step,
        progress_units_callback=None,
    ):
        return pd.DataFrame(
            [
                {
                    "ratio": 1.0,
                    "valid_pct": 20.0,
                    "invalid_pct": 10.0,
                    "filtered_pct": 70.0,
                }
            ]
        )

    def fake_build_ensembled(pre_ensemble_beads, ensemble_cache, ratio):
        return pd.DataFrame(
            {
                "x": pre_ensemble_beads["x"],
                "y": pre_ensemble_beads["y"],
                "cy0": [3, 4],
                "cy1": [5, 6],
            }
        )

    monkeypatch.setattr(image_processing, "beadfinding", fail_beadfinding)
    monkeypatch.setattr(image_processing, "load_custom_model", fake_load_custom_model)
    monkeypatch.setattr(
        image_processing,
        "_detect_bead_centers_with_stardist",
        fake_detect_bead_centers_with_stardist,
    )
    def fake_label_and_assign(
        bead_df,
        plane_readers,
        metadata_list,
        max_size,
        model,
        block_size=700,
        prob_thresh=0.1,
        n_tiles=1,
        nms_thresh=0.1,
        progress_units_callback=None,
        progress_callback=None,
        **kwargs,
    ):
        label_kwargs = {
            "block_size": block_size,
            "prob_thresh": prob_thresh,
            "n_tiles": n_tiles,
            "nms_thresh": nms_thresh,
            "progress_callback": progress_callback,
        }
        if (
            "progress_units_callback"
            in fake_get_labels_from_cycles_with_prob.__code__.co_varnames
        ):
            label_kwargs["progress_units_callback"] = progress_units_callback
        fake_get_labels_from_cycles_with_prob(
            plane_readers,
            metadata_list,
            max_size,
            model,
            **label_kwargs,
        )
        return fake_assign(bead_df, None)

    monkeypatch.setattr(
        image_processing,
        "label_and_assign_fluorescence",
        fake_label_and_assign,
    )
    monkeypatch.setattr(
        image_processing, "enforce_single_layer_per_cycle", fake_enforce
    )
    monkeypatch.setattr(image_processing, "resolve_layers_to_cycles", fake_resolve)
    monkeypatch.setattr(
        image_processing, "_compute_voronoi_ensemble_cache", fake_compute_cache
    )
    monkeypatch.setattr(
        image_processing, "compute_ensemble_sweep_stats", fake_sweep_stats
    )
    monkeypatch.setattr(
        image_processing, "build_ensembled_beads_from_cache", fake_build_ensembled
    )

    results = image_processing.process_beads(
        brightfield=brightfield,
        tifs=tifs,
        max_size=40,
        signal_to_noise_cutoff=0.1,
        use_stardist=True,
        stardist_use_guess_tiles=True,
        stardist_n_tiles=5,
        use_stardist_bead_centers=True,
    )

    assert results is not None
    assert calls["detect"] == {"max_size": 40, "n_tiles": 0}


def test_process_beads_stardist_forwards_progress_units_callback(monkeypatch):
    calls = {"progress_units": []}
    tifs = _build_tifs(max_size=50, channels=3, cycles=2)
    brightfield = np.zeros((50, 50), dtype=np.uint16)

    def fake_beadfinding(
        brightfield,
        num_tiles=10,
        px_overlap=100,
        workers=10,
        area_multiplier=1.8,
        is_running_callback=None,
        progress_units_callback=None,
        progress_callback=None,
    ):
        return np.array([[20, 20], [30, 30]], dtype=np.float32)

    def fake_load_custom_model(model_dir):
        return object()

    def fake_get_labels_from_cycles_with_prob(
        cycles,
        metadata_list,
        max_size,
        model,
        block_size=700,
        prob_thresh=0.1,
        n_tiles=1,
        nms_thresh=0.1,
        progress_units_callback=None,
        progress_callback=None,
    ):
        if progress_units_callback:
            progress_units_callback("activation_regions", 1, 4)
            progress_units_callback("activation_regions", 4, 4)
        out = []
        for _ in cycles:
            layer0 = {
                "lbl": np.ones((50, 50), dtype=np.int32),
                "prob_lut": np.array([0.0, 0.8], dtype=np.float32),
            }
            layer1 = {
                "lbl": np.ones((50, 50), dtype=np.int32),
                "prob_lut": np.array([0.0, 0.7], dtype=np.float32),
            }
            out.append([layer0, layer1])
        return out

    def fake_assign(bead_df, cycle_labels, **kwargs):
        out = bead_df.copy()
        out["cy0_0"] = np.array([1, 0], dtype=np.int32)
        out["cy0_1"] = np.array([0, 1], dtype=np.int32)
        out["cy1_0"] = np.array([0, 1], dtype=np.int32)
        out["cy1_1"] = np.array([1, 0], dtype=np.int32)
        out["cy0_0_prob"] = np.array([0.9, 0.0], dtype=np.float32)
        out["cy0_1_prob"] = np.array([0.0, 0.8], dtype=np.float32)
        out["cy1_0_prob"] = np.array([0.0, 0.7], dtype=np.float32)
        out["cy1_1_prob"] = np.array([0.85, 0.0], dtype=np.float32)
        return out

    def fake_enforce(df, **kwargs):
        return df

    def fake_resolve(df, num_cycles, num_layers, invalid_value=255):
        return pd.DataFrame({"x": df["x"], "y": df["y"], "cy0": [0, 1], "cy1": [1, 0]})

    def fake_compute_cache(
        bead_df,
        cycles,
        metadata_list,
        max_size,
        min_assigned_value=0.1,
        border_erosion=0,
        progress_units_callback=None,
    ):
        if progress_units_callback:
            progress_units_callback("voronoi_cache", 1, 3)
            progress_units_callback("voronoi_cache", 3, 3)
        return {"cached": True}

    def fake_sweep_stats(
        pre_ensemble_beads,
        ensemble_cache,
        start,
        end,
        step,
        progress_units_callback=None,
    ):
        if progress_units_callback:
            progress_units_callback("voronoi_sweep", 1, 2)
            progress_units_callback("voronoi_sweep", 2, 2)
        return pd.DataFrame(
            [
                {
                    "ratio": 1.0,
                    "valid_pct": 20.0,
                    "invalid_pct": 10.0,
                    "filtered_pct": 70.0,
                },
                {
                    "ratio": 1.05,
                    "valid_pct": 21.0,
                    "invalid_pct": 9.0,
                    "filtered_pct": 70.0,
                },
            ]
        )

    def fake_build_ensembled(pre_ensemble_beads, ensemble_cache, ratio):
        return pd.DataFrame(
            {
                "x": pre_ensemble_beads["x"],
                "y": pre_ensemble_beads["y"],
                "cy0": [3, 4],
                "cy1": [5, 6],
            }
        )

    monkeypatch.setattr(image_processing, "beadfinding", fake_beadfinding)
    monkeypatch.setattr(image_processing, "load_custom_model", fake_load_custom_model)
    def fake_label_and_assign(
        bead_df,
        plane_readers,
        metadata_list,
        max_size,
        model,
        block_size=700,
        prob_thresh=0.1,
        n_tiles=1,
        nms_thresh=0.1,
        progress_units_callback=None,
        progress_callback=None,
        **kwargs,
    ):
        label_kwargs = {
            "block_size": block_size,
            "prob_thresh": prob_thresh,
            "n_tiles": n_tiles,
            "nms_thresh": nms_thresh,
            "progress_callback": progress_callback,
        }
        if (
            "progress_units_callback"
            in fake_get_labels_from_cycles_with_prob.__code__.co_varnames
        ):
            label_kwargs["progress_units_callback"] = progress_units_callback
        fake_get_labels_from_cycles_with_prob(
            plane_readers,
            metadata_list,
            max_size,
            model,
            **label_kwargs,
        )
        return fake_assign(bead_df, None)

    monkeypatch.setattr(
        image_processing,
        "label_and_assign_fluorescence",
        fake_label_and_assign,
    )
    monkeypatch.setattr(
        image_processing, "enforce_single_layer_per_cycle", fake_enforce
    )
    monkeypatch.setattr(image_processing, "resolve_layers_to_cycles", fake_resolve)
    monkeypatch.setattr(
        image_processing, "_compute_voronoi_ensemble_cache", fake_compute_cache
    )
    monkeypatch.setattr(
        image_processing, "compute_ensemble_sweep_stats", fake_sweep_stats
    )
    monkeypatch.setattr(
        image_processing, "build_ensembled_beads_from_cache", fake_build_ensembled
    )

    def progress_units_callback(stage, done, total):
        calls["progress_units"].append((stage, done, total))

    results = image_processing.process_beads(
        brightfield=brightfield,
        tifs=tifs,
        max_size=50,
        signal_to_noise_cutoff=0.1,
        use_stardist=True,
        model_name="model_5_400epoch",
        progress_units_callback=progress_units_callback,
    )

    assert results is not None
    assert ("activation_regions", 4, 4) in calls["progress_units"]
    assert ("voronoi_cache", 3, 3) in calls["progress_units"]
    assert ("voronoi_sweep", 2, 2) in calls["progress_units"]


def test_process_beads_stardist_uses_stricter_prob_thresh_for_large_images(monkeypatch):
    calls = {}
    tifs = _build_tifs(max_size=64, channels=3, cycles=2)
    brightfield = np.zeros((64, 64), dtype=np.uint16)

    def fake_beadfinding(
        brightfield,
        num_tiles=10,
        px_overlap=100,
        workers=10,
        area_multiplier=1.8,
        is_running_callback=None,
        progress_units_callback=None,
        progress_callback=None,
    ):
        return np.array([[20, 20], [30, 30]], dtype=np.float32)

    def fake_load_custom_model(model_dir):
        return object()

    def fake_get_labels_from_cycles_with_prob(
        cycles,
        metadata_list,
        max_size,
        model,
        block_size=700,
        prob_thresh=0.1,
        n_tiles=1,
        nms_thresh=0.1,
        progress_units_callback=None,
        progress_callback=None,
    ):
        calls["labels"] = {"prob_thresh": prob_thresh, "block_size": block_size}
        out = []
        for _ in cycles:
            out.append(
                [
                    {
                        "lbl": np.ones((64, 64), dtype=np.int32),
                        "prob_lut": np.array([0.0, 0.8], dtype=np.float32),
                    },
                    {
                        "lbl": np.ones((64, 64), dtype=np.int32),
                        "prob_lut": np.array([0.0, 0.7], dtype=np.float32),
                    },
                ]
            )
        return out

    def fake_assign(bead_df, cycle_labels, **kwargs):
        out = bead_df.copy()
        out["cy0_0"] = np.array([1, 0], dtype=np.int32)
        out["cy0_1"] = np.array([0, 1], dtype=np.int32)
        out["cy1_0"] = np.array([0, 1], dtype=np.int32)
        out["cy1_1"] = np.array([1, 0], dtype=np.int32)
        out["cy0_0_prob"] = np.array([0.9, 0.0], dtype=np.float32)
        out["cy0_1_prob"] = np.array([0.0, 0.8], dtype=np.float32)
        out["cy1_0_prob"] = np.array([0.0, 0.7], dtype=np.float32)
        out["cy1_1_prob"] = np.array([0.85, 0.0], dtype=np.float32)
        return out

    def fake_enforce(df, **kwargs):
        return df

    def fake_resolve(df, num_cycles, num_layers, invalid_value=255):
        return pd.DataFrame({"x": df["x"], "y": df["y"], "cy0": [0, 1], "cy1": [1, 0]})

    def fake_compute_cache(
        bead_df,
        cycles,
        metadata_list,
        max_size,
        min_assigned_value=0.1,
        border_erosion=0,
        progress_units_callback=None,
    ):
        return {"cached": True}

    def fake_sweep_stats(
        pre_ensemble_beads,
        ensemble_cache,
        start,
        end,
        step,
        progress_units_callback=None,
    ):
        return pd.DataFrame(
            [
                {
                    "ratio": 1.0,
                    "valid_pct": 20.0,
                    "invalid_pct": 10.0,
                    "filtered_pct": 70.0,
                }
            ]
        )

    def fake_build_ensembled(pre_ensemble_beads, ensemble_cache, ratio):
        return pd.DataFrame(
            {
                "x": pre_ensemble_beads["x"],
                "y": pre_ensemble_beads["y"],
                "cy0": [3, 4],
                "cy1": [5, 6],
            }
        )

    monkeypatch.setattr(image_processing, "beadfinding", fake_beadfinding)
    monkeypatch.setattr(image_processing, "load_custom_model", fake_load_custom_model)
    def fake_label_and_assign(
        bead_df,
        plane_readers,
        metadata_list,
        max_size,
        model,
        block_size=700,
        prob_thresh=0.1,
        n_tiles=1,
        nms_thresh=0.1,
        progress_units_callback=None,
        progress_callback=None,
        **kwargs,
    ):
        label_kwargs = {
            "block_size": block_size,
            "prob_thresh": prob_thresh,
            "n_tiles": n_tiles,
            "nms_thresh": nms_thresh,
            "progress_callback": progress_callback,
        }
        if (
            "progress_units_callback"
            in fake_get_labels_from_cycles_with_prob.__code__.co_varnames
        ):
            label_kwargs["progress_units_callback"] = progress_units_callback
        fake_get_labels_from_cycles_with_prob(
            plane_readers,
            metadata_list,
            max_size,
            model,
            **label_kwargs,
        )
        return fake_assign(bead_df, None)

    monkeypatch.setattr(
        image_processing,
        "label_and_assign_fluorescence",
        fake_label_and_assign,
    )
    monkeypatch.setattr(
        image_processing, "enforce_single_layer_per_cycle", fake_enforce
    )
    monkeypatch.setattr(image_processing, "resolve_layers_to_cycles", fake_resolve)
    monkeypatch.setattr(
        image_processing, "_compute_voronoi_ensemble_cache", fake_compute_cache
    )
    monkeypatch.setattr(
        image_processing, "compute_ensemble_sweep_stats", fake_sweep_stats
    )
    monkeypatch.setattr(
        image_processing, "build_ensembled_beads_from_cache", fake_build_ensembled
    )

    results = image_processing.process_beads(
        brightfield=brightfield,
        tifs=tifs,
        max_size=5000,
        signal_to_noise_cutoff=0.1,
        use_stardist=True,
        model_name="model_5_400epoch",
    )

    assert results is not None
    assert calls["labels"]["prob_thresh"] == 0.25
    assert calls["labels"]["block_size"] == 2000


def test_process_beads_legacy_forwards_progress_units_callback(monkeypatch):
    calls = {"progress_units": []}
    tifs = _build_tifs(max_size=32, channels=3, cycles=2)
    brightfield = np.zeros((32, 32), dtype=np.uint16)

    legacy_df = pd.DataFrame({"x": [12.0], "y": [13.0], "cy0": [1], "cy1": [2]})

    def fake_beadfinding(
        brightfield,
        num_tiles=10,
        px_overlap=100,
        workers=10,
        area_multiplier=1.8,
        is_running_callback=None,
        progress_units_callback=None,
        progress_callback=None,
    ):
        return np.array([[12, 13]], dtype=np.uint16)

    def fake_get_excel(
        beads,
        signal_to_noise_cutoff,
        tifs,
        max_size,
        layer_threshold_dict=None,
        progress_callback=None,
        is_running_callback=None,
        roi_coords=None,
        n_workers=10,
        radius=2,
        use_stardist=False,
        model_name="model_5_400epoch",
        progress_units_callback=None,
    ):
        if progress_units_callback:
            progress_units_callback("activation_regions", 1, 2)
            progress_units_callback("activation_regions", 2, 2)
        return legacy_df.copy(), legacy_df.copy()

    monkeypatch.setattr(image_processing, "beadfinding", fake_beadfinding)
    monkeypatch.setattr(image_processing, "get_excel", fake_get_excel)

    def progress_units_callback(stage, done, total):
        calls["progress_units"].append((stage, done, total))

    results = image_processing.process_beads(
        brightfield=brightfield,
        tifs=tifs,
        max_size=32,
        signal_to_noise_cutoff=0.1,
        use_stardist=False,
        model_name="model_5_400epoch",
        progress_units_callback=progress_units_callback,
    )

    assert results is not None
    assert ("activation_regions", 2, 2) in calls["progress_units"]
