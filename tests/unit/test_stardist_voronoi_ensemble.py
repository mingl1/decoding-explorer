import numpy as np
import pandas as pd

import image_processing


def _cache_for_rows(n_rows, *, min_assigned_value=0.1):
    return {
        "assigned_layers": {
            "cy0": np.zeros(n_rows, dtype=np.uint8),
            "cy1": np.zeros(n_rows, dtype=np.uint8),
        },
        "assigned_values": {
            "cy0": np.ones(n_rows, dtype=np.float32),
            "cy1": np.ones(n_rows, dtype=np.float32),
        },
        "assigned_margins": {
            "cy0": np.ones(n_rows, dtype=np.float32),
            "cy1": np.ones(n_rows, dtype=np.float32),
        },
        "min_assigned_value": float(min_assigned_value),
        "num_cycles": 2,
    }


def test_build_ensembled_beads_uses_literal_batch_merge_rule():
    pre_df = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0],
            "y": [10.0, 20.0, 30.0],
            "cy0": [255, 2, 255],
            "cy1": [255, 3, 255],
        }
    )
    cache = _cache_for_rows(3)
    cache["assigned_layers"]["cy0"] = np.array([5, 7, 9], dtype=np.uint8)
    cache["assigned_layers"]["cy1"] = np.array([6, 8, 10], dtype=np.uint8)
    cache["assigned_values"]["cy0"] = np.array([0.3, 0.3, 0.05], dtype=np.float32)
    cache["assigned_values"]["cy1"] = np.array([0.3, 0.3, 0.05], dtype=np.float32)

    out = image_processing.build_ensembled_beads_from_cache(
        pre_ensemble_beads=pre_df,
        ensemble_cache=cache,
        ratio=1.0,
    )

    assert out["cy0"].tolist() == [5, 2, 255]
    assert out["cy1"].tolist() == [6, 3, 255]


def test_ensemble_replacement_overwrites_cycle_confidence():
    pre_df = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0],
            "y": [10.0, 20.0, 30.0],
            "cy0": [255, 2, 255],
            "cy1": [255, 3, 255],
            "cy0_confidence": [0.2, 0.8, 0.0],
            "cy1_confidence": [0.15, 0.7, 0.0],
        }
    )
    cache = _cache_for_rows(3)
    cache["assigned_layers"]["cy0"] = np.array([5, 7, 9], dtype=np.uint8)
    cache["assigned_layers"]["cy1"] = np.array([6, 8, 10], dtype=np.uint8)
    cache["assigned_values"]["cy0"] = np.array([0.3, 0.4, 0.05], dtype=np.float32)
    cache["assigned_values"]["cy1"] = np.array([0.55, 0.4, 0.05], dtype=np.float32)

    out = image_processing.build_ensembled_beads_from_cache(
        pre_ensemble_beads=pre_df,
        ensemble_cache=cache,
        ratio=1.0,
    )

    assert out["cy0"].tolist() == [5, 2, 255]
    assert out["cy1"].tolist() == [6, 3, 255]
    assert np.isclose(out.loc[0, "cy0_confidence"], 0.3)
    assert np.isclose(out.loc[0, "cy1_confidence"], 0.55)
    assert np.isclose(out.loc[1, "cy0_confidence"], 0.8)
    assert np.isclose(out.loc[1, "cy1_confidence"], 0.7)
    assert out.loc[2, "cy0"] == 255
    assert np.isclose(out.loc[2, "cy0_confidence"], 0.0)
    assert np.isclose(out.loc[2, "cy1_confidence"], 0.0)


def test_build_bead_export_frame_ready_omits_confidence():
    beads = pd.DataFrame(
        {
            "x": [1.0],
            "y": [2.0],
            "cy0": [1],
            "cy1": [3],
            "cy0_confidence": [0.4],
            "cy1_confidence": [0.9],
        }
    )
    ready = image_processing.build_bead_export_frame(beads, "ready")
    comprehensive = image_processing.build_bead_export_frame(beads, "comprehensive")

    assert list(ready.columns) == ["x", "y", "cy0", "cy1"]
    assert list(comprehensive.columns) == [
        "x",
        "y",
        "cy0",
        "cy1",
        "cy0_confidence",
        "cy1_confidence",
    ]
    assert comprehensive.loc[0, "cy0_confidence"] == 0.4


def test_build_bead_export_frame_blanks_missing_confidence():
    beads = pd.DataFrame({"x": [1.0], "y": [2.0], "cy0": [1]})
    comprehensive = image_processing.build_bead_export_frame(beads, "comprehensive")

    assert list(comprehensive.columns) == ["x", "y", "cy0", "cy0_confidence"]
    assert np.isnan(comprehensive.loc[0, "cy0_confidence"])


def test_compute_ensemble_sweep_stats_metrics_are_post_merge(monkeypatch):
    pre_df = pd.DataFrame(
        {
            "x": [11.0, 22.0],
            "y": [11.0, 22.0],
            "cy0": [255, 1],
            "cy1": [255, 1],
        }
    )
    cache = _cache_for_rows(2)
    cache["assigned_layers"]["cy0"] = np.array([4, 2], dtype=np.uint8)
    cache["assigned_layers"]["cy1"] = np.array([4, 2], dtype=np.uint8)
    cache["assigned_values"]["cy0"] = np.array([0.4, 0.4], dtype=np.float32)
    cache["assigned_values"]["cy1"] = np.array([0.4, 0.4], dtype=np.float32)
    cache["assigned_margins"]["cy0"] = np.array([1.0, 1.5], dtype=np.float32)
    cache["assigned_margins"]["cy1"] = np.array([1.0, 1.5], dtype=np.float32)

    seen_cy0 = []

    def fake_get_error(bead_df, protein_profile_df=None):
        seen_cy0.append(bead_df["cy0"].astype(int).tolist())
        invalid = int((bead_df["cy0"] == 255).sum())
        filtered = int((bead_df["cy0"] >= 254).sum())
        return {
            "invalid_count": invalid,
            "filtered_count": filtered,
            "mean_beads_per_protein": 1.0,
            "invalid_error_percentage": float(invalid),
            "filtered_percentage": (filtered / len(bead_df)) * 100,
        }

    monkeypatch.setattr(image_processing, "get_error", fake_get_error)

    sweep_df = image_processing.compute_ensemble_sweep_stats(
        pre_ensemble_beads=pre_df,
        ensemble_cache=cache,
        start=1.0,
        end=1.1,
        step=0.1,
    )

    assert sweep_df["ratio"].tolist() == [1.0, 1.1]
    assert seen_cy0[0] == [4, 1]
    assert seen_cy0[1] == [255, 1]
    assert sweep_df.loc[0, "invalid_count"] == 0
    assert sweep_df.loc[1, "invalid_count"] == 1


def test_merge_copies_later_cycles_when_cy0_is_unassigned():
    pre_df = pd.DataFrame(
        {
            "x": [10.0, 20.0],
            "y": [10.0, 20.0],
            "cy0": [255, 2],
            "cy1": [255, 3],
            "cy2": [255, 4],
        }
    )
    cache = {
        "assigned_layers": {
            "cy0": np.array([5, 7], dtype=np.uint8),
            "cy1": np.array([6, 8], dtype=np.uint8),
            "cy2": np.array([1, 9], dtype=np.uint8),
        },
        "assigned_values": {
            "cy0": np.array([0.4, 0.4], dtype=np.float32),
            "cy1": np.array([0.4, 0.4], dtype=np.float32),
            "cy2": np.array([0.5, 0.4], dtype=np.float32),
        },
        "assigned_margins": {
            "cy0": np.ones(2, dtype=np.float32),
            "cy1": np.ones(2, dtype=np.float32),
            "cy2": np.ones(2, dtype=np.float32),
        },
        "min_assigned_value": 0.1,
        "num_cycles": 3,
    }

    out = image_processing.build_ensembled_beads_from_cache(pre_df, cache, 1.0)

    assert out["cy0"].tolist() == [5, 2]
    assert out["cy1"].tolist() == [6, 3]
    assert out["cy2"].tolist() == [1, 4]
    assert np.isclose(out.loc[0, "cy2_confidence"], 0.5)
    assert np.isnan(out.loc[1, "cy2_confidence"])


def test_merge_leaves_every_cycle_unassigned_when_voronoi_gate_is_below_threshold():
    pre_df = pd.DataFrame(
        {
            "x": [10.0],
            "y": [10.0],
            "cy0": [255],
            "cy1": [255],
            "cy2": [255],
        }
    )
    cache = {
        "assigned_layers": {
            "cy0": np.array([5], dtype=np.uint8),
            "cy1": np.array([6], dtype=np.uint8),
            "cy2": np.array([1], dtype=np.uint8),
        },
        "assigned_values": {
            "cy0": np.array([0.05], dtype=np.float32),
            "cy1": np.array([0.9], dtype=np.float32),
            "cy2": np.array([0.9], dtype=np.float32),
        },
        "assigned_margins": {
            "cy0": np.ones(1, dtype=np.float32),
            "cy1": np.ones(1, dtype=np.float32),
            "cy2": np.ones(1, dtype=np.float32),
        },
        "min_assigned_value": 0.1,
        "num_cycles": 3,
    }

    out = image_processing.build_ensembled_beads_from_cache(pre_df, cache, 1.0)

    assert out["cy0"].tolist() == [255]
    assert out["cy1"].tolist() == [255]
    assert out["cy2"].tolist() == [255]


def test_get_error_without_profile_filters_later_cycle_saturation():
    bead_df = pd.DataFrame(
        {
            "cy0": [1, 1, 1],
            "cy1": [2, 2, 2],
            "cy2": [3, 255, 3],
        }
    )

    stats = image_processing.get_error(bead_df)

    assert stats["filtered_count"] == 1
    assert stats["invalid_count"] == 0
