from pathlib import Path

import numpy as np
import pandas as pd

import image_processing


def _locations():
    return pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})


def test_stardist_calls_use_highest_probability_and_keep_zeros():
    frame = _locations()
    frame["cy0_0_prob"] = [0.2, 0.0]
    frame["cy0_1_prob"] = [0.9, 0.0]
    frame["cy1_0_prob"] = [0.0, 0.4]
    frame["cy1_1_prob"] = [0.0, 0.1]
    calls = image_processing.stardist_calls_from_layer_probs(
        frame, num_cycles=2, num_layers=2, min_probability=0.0
    )
    assert calls["cy0"].tolist() == [1, 255]
    assert calls["cy1"].tolist() == [255, 0]
    np.testing.assert_allclose(calls["cy0_confidence"], [0.9, 0.0])
    np.testing.assert_allclose(calls["cy1_confidence"], [0.0, 0.4])
    np.testing.assert_allclose(calls["cy0_p0"], [0.2, 0.0])
    np.testing.assert_allclose(calls["cy0_p1"], [0.9, 0.0])


def test_stardist_dropout_blanks_color_and_keeps_confidence():
    frame = _locations().iloc[:1].copy()
    frame["cy0_0_prob"] = [0.2]
    frame["cy0_1_prob"] = [0.05]
    calls = image_processing.stardist_calls_from_layer_probs(
        frame, num_cycles=1, num_layers=2, min_probability=0.5
    )
    assert calls["cy0"].tolist() == [255]
    np.testing.assert_allclose(calls["cy0_confidence"], [0.2])


def test_stardist_calls_cover_sixteen_cycles():
    frame = _locations().iloc[:1].copy()
    for cycle in range(16):
        frame[f"cy{cycle}_0_prob"] = [0.0]
        frame[f"cy{cycle}_1_prob"] = [0.3 if cycle == 15 else 0.0]
        frame[f"cy{cycle}_2_prob"] = [0.0]
    calls = image_processing.stardist_calls_from_layer_probs(
        frame, num_cycles=16, num_layers=3
    )
    assert calls["cy0"].tolist() == [255]
    assert calls["cy15"].tolist() == [1]
    np.testing.assert_allclose(calls["cy15_confidence"], [0.3])
    assert "cy15_p2" in calls.columns


def test_voronoi_margin_uses_raw_intensity():
    medians = {
        "cy0_0": np.array([10.0, 0.0]),
        "cy0_1": np.array([2.0, 0.0]),
        "cy0_2": np.array([1.0, 4.0]),
    }
    calls = image_processing.voronoi_calls_from_medians(
        _locations(), medians, min_intensity=0.0
    )
    assert calls["cy0"].tolist() == [0, 2]
    np.testing.assert_allclose(calls["cy0_intensity"], [10.0, 4.0])
    np.testing.assert_allclose(calls["cy0_margin"], [8.0 / 12.0, 1.0])
    np.testing.assert_allclose(calls["cy0_i1"], [2.0, 0.0])


def test_voronoi_dropout_blanks_color_and_keeps_margin():
    medians = {"cy0_0": np.array([3.0]), "cy0_1": np.array([1.0])}
    calls = image_processing.voronoi_calls_from_medians(
        _locations().iloc[:1], medians, min_intensity=5.0
    )
    assert calls["cy0"].tolist() == [255]
    np.testing.assert_allclose(calls["cy0_intensity"], [3.0])
    np.testing.assert_allclose(calls["cy0_margin"], [2.0 / 4.0])


def test_voronoi_all_zero_intensity_is_unassigned():
    medians = {"cy0_0": np.array([0.0]), "cy0_1": np.array([0.0])}
    calls = image_processing.voronoi_calls_from_medians(_locations().iloc[:1], medians)
    assert calls["cy0"].tolist() == [255]
    np.testing.assert_allclose(calls["cy0_margin"], [0.0])


def test_write_call_tables_uses_csv_when_excel_would_overflow(tmp_path, monkeypatch):
    monkeypatch.setattr(image_processing, "EXCEL_DATA_ROW_LIMIT", 2)
    stardist = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0], "cy0": [0, 1, 255]}
    )
    voronoi = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [1.0, 2.0, 3.0],
            "cy0": [0, 1, 255],
            "cy0_margin": [0.5, 0.2, 0.0],
        }
    )
    written = image_processing.write_bead_call_tables(
        tmp_path, stardist, voronoi, file_format="xlsx"
    )
    assert [Path(path).name for path in written] == [
        "beads_stardist.csv",
        "beads_voronoi.csv",
    ]
    loaded = pd.read_csv(written[1])
    assert loaded["cy0_margin"].tolist() == [0.5, 0.2, 0.0]


def test_write_call_tables_excel_has_both_sheets(tmp_path):
    stardist = pd.DataFrame({"x": [1.0], "y": [2.0], "cy0": [1], "cy0_confidence": [0.8]})
    voronoi = pd.DataFrame({"x": [1.0], "y": [2.0], "cy0": [0], "cy0_margin": [0.4]})
    written = image_processing.write_bead_call_tables(
        tmp_path, stardist, voronoi, file_format="xlsx"
    )
    assert len(written) == 1
    sheets = pd.read_excel(written[0], sheet_name=None)
    assert list(sheets) == ["stardist", "voronoi"]
    assert sheets["stardist"]["cy0_confidence"].tolist() == [0.8]
    assert sheets["voronoi"]["cy0"].tolist() == [0]
