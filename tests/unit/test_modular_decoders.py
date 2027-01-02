"""Unit and integration tests for modular decoders, lr_v9, PostFilter, and confidence export."""

from __future__ import annotations

import threading
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import image_processing
from decoders import (
    DEFAULT_DECODER_ID,
    DecoderParam,
    DecoderSpec,
    HeuristicAbstainPostFilter,
    get_decoder,
    list_decoders,
    register_decoder,
)
from decoders.heuristic_classifier import assign_cycle_colors_lr_v9
from decoders.registry import _REGISTRY
from heuristic_v8 import score_abstain_v9, score_cycle_v9_logits
from model.file_item import FileItem, MetaData
from model.status_enum import FileStatus
from viewmodel.bead_eta_estimator import (
    HEURISTIC_PRIORS_PER_PIXEL_SQ,
    HEURISTIC_STAGE_ORDER,
    BeadEtaEstimator,
)
from viewmodel.eta_profile_store import EtaProfileStore
from viewmodel.tasks import bead_generation_task


def _reader_from_stack(stack):
    def reader(channel_index, stack=stack):
        return np.array(stack[int(channel_index)], copy=True)

    return reader


def _synthetic_two_cycle_data(n_channels: int = 4, size: int = 48):
    rng = np.random.default_rng(7)
    stacks = []
    coords = []
    expected = [[], []]
    step = 10
    for c_idx in range(2):
        stack = (
            rng.normal(500.0, 15.0, size=(n_channels + 1, size, size))
            .clip(0, 65535)
            .astype(np.float32)
        )
        idx = 0
        for y in range(8, size - 6, step):
            for x in range(8, size - 6, step):
                ch = (idx + c_idx) % n_channels
                yy, xx = np.ogrid[:size, :size]
                ring = (np.hypot(xx - x, yy - y) <= 2.6).astype(np.float32)
                if idx == 15:
                    stack[1] += 300.0 * ring
                    stack[2] += 300.0 * ring
                else:
                    stack[ch + 1] += 4000.0 * ring
                if c_idx == 0:
                    coords.append((float(x), float(y)))
                expected[c_idx].append(ch)
                idx += 1
        stacks.append(stack)
    beads = pd.DataFrame(coords, columns=["x", "y"])
    metas = []
    for _ in range(2):
        md = MetaData(max_size=size, reference_channel=0)
        md.flors_layers = list(range(1, n_channels + 1))
        metas.append(md)
    return stacks, beads, expected, metas


def test_registry_contains_builtins_and_default_is_heuristic_lr_v9():
    ids = [spec.id for spec in list_decoders()]
    assert DEFAULT_DECODER_ID == "heuristic_lr_v9"
    assert ids[0] == "heuristic_lr_v9"
    assert "stardist_voronoi" in ids
    assert "legacy_watershed" in ids
    assert get_decoder("heuristic_lr_v9").eta_mode == "heuristic"


def test_custom_registered_decoder_auto_populates_gui_panel(qapp):
    from view.decoding_workflow_panel import DecodingWorkflowPanel
    from viewmodel.metadata_vm import MetadataVM

    custom_id = "test_custom_decoder_v10"
    custom_spec = DecoderSpec(
        id=custom_id,
        display_name="Custom Test Decoder v10",
        description="Experimental plug-in decoder.",
        eta_mode="heuristic",
        lazy_tifs=True,
        params=(
            DecoderParam(
                name="alpha",
                label="Alpha",
                kind="float",
                default=0.75,
                min_value=0.0,
            ),
            DecoderParam(
                name="mode",
                label="Mode",
                kind="choice",
                default="fast",
                choices=(("Fast", "fast"), ("Accurate", "accurate")),
            ),
            DecoderParam(
                name="refine",
                label="Refine Centers",
                kind="bool",
                default=True,
            ),
        ),
        runner=lambda **kwargs: None,
    )
    register_decoder(custom_spec, overwrite=True)
    try:
        panel = DecodingWorkflowPanel(None, vm=MetadataVM())
        combo_ids = [
            panel.decoder_combo.itemData(i) for i in range(panel.decoder_combo.count())
        ]
        assert custom_id in combo_ids

        panel.set_decoder(custom_id)
        dec_id, params = panel.get_decoder_selection()
        assert dec_id == custom_id
        assert params == {"alpha": 0.75, "mode": "fast", "refine": True}
        assert panel.decoder_desc_label.text() == "Experimental plug-in decoder."
    finally:
        _REGISTRY.pop(custom_id, None)


@pytest.mark.parametrize("n_channels", [2, 3, 4, 6, 16])
def test_lr_v9_scales_to_arbitrary_channel_counts(n_channels):
    stacks, beads, expected, metas = _synthetic_two_cycle_data(n_channels=n_channels)
    assigned = assign_cycle_colors_lr_v9(
        beads,
        [_reader_from_stack(stacks[0])],
        [metas[0]],
        48,
        abstain_threshold=-1e9,
    )
    assert assigned["cy0"].tolist()[:15] == expected[0][:15]


def test_lr_v9_is_permutation_equivariant_and_cycle_agnostic():
    stacks, beads, _, _ = _synthetic_two_cycle_data(n_channels=4)
    perm = [2, 0, 3, 1]
    inv_perm = np.argsort(perm)
    planes = [stacks[0][i] for i in range(1, 5)]
    perm_planes = [planes[p] for p in perm]
    xy = beads[["x", "y"]].to_numpy(dtype=np.float64)

    lo, _, uo = score_cycle_v9_logits(planes, xy, return_dead_mask=True, return_unc=True)
    lp, _, up = score_cycle_v9_logits(
        perm_planes, xy, return_dead_mask=True, return_unc=True
    )
    np.testing.assert_allclose(lp[:, inv_perm], lo, atol=1e-3)
    ao = score_abstain_v9([lo, lo], [uo, uo])
    ap = score_abstain_v9([lp, lp], [up, up])
    np.testing.assert_allclose(ap, ao, atol=1e-3)

    # Arbitrary cycle count T=3
    a_t3 = score_abstain_v9([lo, lo, lo], [uo, uo, uo])
    assert a_t3.shape == (len(xy),) and np.all(np.isfinite(a_t3))


def test_lr_v9_emits_confidence_progress_cancel_and_post_filter_data():
    stacks, beads, _, metas = _synthetic_two_cycle_data()
    readers = [_reader_from_stack(s) for s in stacks]

    progress_msgs = []
    unit_events = []

    assigned, pf_data = assign_cycle_colors_lr_v9(
        beads,
        readers,
        metas,
        48,
        progress_callback=progress_msgs.append,
        progress_units_callback=lambda st, d, t: unit_events.append((st, d, t)),
        return_post_filter_data=True,
    )

    assert "cy0_confidence" in assigned.columns
    assert "cy1_confidence" in assigned.columns
    assert "bead_confidence" in assigned.columns
    assert (assigned["bead_confidence"] >= 0.0).all()
    assert (assigned["bead_confidence"] <= 1.0).all()
    assert len(progress_msgs) == 2
    assert unit_events == [("heuristic_classify", 1, 2), ("heuristic_classify", 2, 2)]
    assert pf_data is not None
    assert set(pf_data.keys()) == {
        "raw_beads",
        "abstain_scores",
        "alive_mask",
        "default_threshold",
    }

    cancelled = assign_cycle_colors_lr_v9(
        beads,
        readers,
        metas,
        48,
        is_running_callback=lambda: False,
        return_post_filter_data=True,
    )
    assert cancelled is None


def test_heuristic_post_filter_live_tuning_and_reset():
    raw_beads = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0, 40.0],
            "y": [10.0, 20.0, 30.0, 40.0],
            "cy0": np.array([0, 1, 2, 3], dtype=np.uint16),
            "cy1": np.array([1, 2, 3, 0], dtype=np.uint16),
            "cy0_confidence": np.array([0.99, 0.92, 0.80, 0.60], dtype=np.float32),
            "cy1_confidence": np.array([0.98, 0.91, 0.78, 0.55], dtype=np.float32),
        }
    )
    scores = np.array([6.0, 4.0, 3.6, 2.0], dtype=np.float32)
    alive = np.array([True, True, True, True], dtype=bool)
    pf = HeuristicAbstainPostFilter(
        raw_beads=raw_beads,
        abstain_scores=scores,
        alive_mask=alive,
        default_threshold=3.8,
        step=0.3,
    )
    assert pf.reset_label == "Reset Filter"
    assert not pf.sweep_stats.empty

    default_df = pf.apply(3.8)
    assert (default_df["cy0"] == 255).tolist() == [False, False, True, True]
    assert (default_df["cy0_confidence"] == 0.0).tolist() == [False, False, True, True]
    assert "bead_confidence" in default_df.columns
    assert float(default_df.loc[0, "bead_confidence"]) > float(
        default_df.loc[3, "bead_confidence"]
    )

    permissive_thr = pf.step_permissive()
    assert permissive_thr == pytest.approx(3.5)
    perm_df = pf.apply(permissive_thr)
    assert (perm_df["cy0"] == 255).tolist() == [False, False, False, True]

    strict_df = pf.apply(4.1)
    assert (strict_df["cy0"] == 255).tolist() == [False, True, True, True]

    reset_df = pf.reset()
    assert pf.applied_value == pytest.approx(3.8)
    assert (reset_df["cy0"] == 255).tolist() == [False, False, True, True]


def test_build_bead_export_frame_includes_bead_confidence_in_comprehensive():
    df_with_bead_conf = pd.DataFrame(
        {
            "x": [1.0],
            "y": [2.0],
            "cy0": [0],
            "cy1": [1],
            "cy0_confidence": [0.95],
            "cy1_confidence": [0.92],
            "bead_confidence": [0.98],
        }
    )
    ready = image_processing.build_bead_export_frame(df_with_bead_conf, "ready")
    comp = image_processing.build_bead_export_frame(df_with_bead_conf, "comprehensive")
    assert list(ready.columns) == ["x", "y", "cy0", "cy1"]
    assert list(comp.columns) == [
        "x",
        "y",
        "cy0",
        "cy1",
        "cy0_confidence",
        "cy1_confidence",
        "bead_confidence",
    ]
    assert float(comp.loc[0, "bead_confidence"]) == pytest.approx(0.98)


def test_main_window_post_filter_buttons_work_for_heuristic_lr_v9(
    mock_main_window, mock_file_item
):
    window = mock_main_window
    raw_beads = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0],
            "y": [10.0, 20.0, 30.0],
            "cy0": np.array([0, 1, 2], dtype=np.uint16),
            "cy1": np.array([1, 2, 0], dtype=np.uint16),
            "cy0_confidence": np.array([0.99, 0.90, 0.70], dtype=np.float32),
            "cy1_confidence": np.array([0.98, 0.89, 0.68], dtype=np.float32),
        }
    )
    pf = HeuristicAbstainPostFilter(
        raw_beads=raw_beads,
        abstain_scores=np.array([5.0, 3.9, 3.4], dtype=np.float32),
        alive_mask=np.array([True, True, True], dtype=bool),
        default_threshold=3.8,
        step=0.25,
    )
    mock_file_item.beads = pf.apply(3.8)
    mock_file_item.post_filter = pf
    mock_file_item.decoder_id = "heuristic_lr_v9"
    mock_file_item.ensemble_sweep_stats = pf.sweep_stats
    mock_file_item.ensemble_ratio_applied = pf.applied_value
    mock_file_item.ensemble_ratio_selected = pf.selected_value
    window.vm.reference_item = mock_file_item
    window.vm.files[mock_file_item.path] = mock_file_item

    window._refresh_ensemble_controls(mock_file_item)
    assert window.metadata_view.reset_ensemble_btn.text() == "Reset Filter"
    assert window.metadata_view.lower_invalid_btn.isEnabled()
    assert window.metadata_view.lower_filter_btn.isEnabled()

    window.lower_invalid_ratio()
    assert mock_file_item.post_filter.applied_value == pytest.approx(4.05)
    assert int((mock_file_item.beads["cy0"] == 255).sum()) == 2

    window.lower_filter_ratio()
    assert mock_file_item.post_filter.applied_value == pytest.approx(3.80)
    assert int((mock_file_item.beads["cy0"] == 255).sum()) == 1

    window.lower_filter_ratio()
    assert mock_file_item.post_filter.applied_value == pytest.approx(3.55)
    window.remove_ensemble_applied_changes()
    assert mock_file_item.post_filter.applied_value == pytest.approx(3.80)


def test_heuristic_eta_estimator_monotonic_and_channel_scaled(tmp_path):
    store = EtaProfileStore(path=str(tmp_path / "heuristic_eta.json"))
    est = BeadEtaEstimator(mode="heuristic", profile_store=store)
    est.set_workload(total_channels=8, max_size_pixels=10000)

    expected_cls = (
        HEURISTIC_PRIORS_PER_PIXEL_SQ["heuristic_classify"] * (10000**2) * 8
    )
    assert est._expected_seconds["heuristic_classify"] == pytest.approx(expected_cls)

    msgs = [
        "Loading images (1/2)",
        "Preprocessing brightfield image...",
        "Initial bead detection (tile 1/10)",
        "Initial bead detection - finalizing",
        "Assigning bead colors (cycle 1/2)",
        "Bead generation complete.",
    ]
    t0 = 1000.0
    progresses = []
    for idx, msg in enumerate(msgs):
        pct, _, _, _ = est.update_from_message(msg, now=t0 + idx + 1.0)
        progresses.append(pct)
    assert len(progresses) == len(HEURISTIC_STAGE_ORDER)
    assert progresses == sorted(progresses)
    assert max(progresses) <= 99

    est.finish(success=True, now=t0 + 10.0)
    reloaded = EtaProfileStore(path=str(tmp_path / "heuristic_eta.json"))
    assert reloaded.runs("heuristic") == 1


def test_bead_generation_task_dispatches_heuristic_lr_v9(tmp_tiff_path):
    ref_path = tmp_tiff_path("heur_ref.tif")
    cy1_path = tmp_tiff_path("heur_cy1.tif")
    ref_item = FileItem(path=ref_path, status=FileStatus.RAW)
    ref_item.metadata.max_size = 32
    ref_item.metadata.reference_channel = 0
    ref_item.working_image = np.zeros((5, 32, 32), dtype=np.uint16)

    cy1_item = FileItem(path=cy1_path, status=FileStatus.RAW)
    cy1_item.metadata.max_size = 32
    cy1_item.metadata.reference_channel = 0
    cy1_item.working_image = np.zeros((5, 32, 32), dtype=np.uint16)
    files = {ref_path: ref_item, cy1_path: cy1_item}

    captured = {}

    def fake_process_beads(*args, **kwargs):
        captured["kwargs"] = kwargs
        raw = pd.DataFrame(
            {
                "x": [12.0],
                "y": [14.0],
                "cy0": np.array([0], dtype=np.uint16),
                "cy1": np.array([1], dtype=np.uint16),
                "cy0_confidence": np.array([0.96], dtype=np.float32),
                "cy1_confidence": np.array([0.94], dtype=np.float32),
                "bead_confidence": np.array([0.98], dtype=np.float32),
            }
        )
        return {
            "beads": raw.copy(),
            "post_resolution_beads": raw.copy(),
            "pre_ensemble_beads": raw.copy(),
            "ensemble_cache": None,
            "ensemble_sweep_stats": pd.DataFrame(),
            "ensemble_ratio_applied": None,
            "post_filter_data": {
                "raw_beads": raw.copy(),
                "abstain_scores": np.array([5.0], dtype=np.float32),
                "alive_mask": np.array([True], dtype=bool),
                "default_threshold": float(kwargs["heuristic_abstain_threshold"]),
            },
            "cycles": {},
            "labeled_image": np.zeros((32, 32), dtype=np.uint16),
        }

    stop = threading.Event()
    gen = bead_generation_task(
        ref_item,
        [ref_item, cy1_item],
        files,
        0.1,
        stop,
        decoder_id="heuristic_lr_v9",
        decoder_params={"strictness": "strict", "area_multiplier": 2.0},
    )
    with patch("image_processing.process_beads", side_effect=fake_process_beads):
        result = None
        try:
            while True:
                next(gen)
        except StopIteration as exc:
            result = exc.value

    assert result is not None
    assert captured["kwargs"]["color_assignment_mode"] == "heuristic"
    assert captured["kwargs"]["skip_voronoi_ensemble"] is True
    assert captured["kwargs"]["area_multiplier"] == 2.0
    assert isinstance(result["post_filter"], HeuristicAbstainPostFilter)
    assert result["decoder_id"] == "heuristic_lr_v9"


def test_on_beads_generated_ignores_none_results():
    from viewmodel.file_manager_vm import FileManagerVM

    vm = FileManagerVM()
    assert vm._on_beads_generated(None, "nonexistent.tif", {}) is None


def test_shading_correction_lut_exact_uint16_parity():
    import cv2
    import utils

    rng = np.random.default_rng(123)
    img = rng.integers(0, 65536, size=(140, 140), dtype=np.uint16)

    bgr_u8 = (cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) / 255.0).astype(np.uint8)
    lab = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mn, mx = np.percentile(l_ch, (0, 100))
    l_sc = np.array(255.0 * (l_ch - mn) / (mx - mn), dtype=np.uint8)
    ts = int(img.shape[0] / 7)
    l_cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(ts, ts)).apply(l_sc)
    bgr_out = cv2.cvtColor(cv2.merge((l_cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    ref = utils.to_uint16(cv2.cvtColor(bgr_out, cv2.COLOR_BGR2GRAY).astype(np.uint16) * 256)

    got = utils.shading_correction(img)
    np.testing.assert_array_equal(got, ref)


def test_score_cycle_v9_adaptive_strips_and_lazy_planes(monkeypatch):
    import heuristic_v8 as hv8
    from decoders.heuristic_classifier import _LazyPlaneSequence

    rng = np.random.default_rng(42)
    h, w, n_beads = 2800, 320, 900
    xy = np.column_stack(
        (
            rng.uniform(20.0, w - 20.0, size=n_beads),
            rng.uniform(20.0, h - 20.0, size=n_beads),
        )
    )
    raw = {}
    for ch in (1, 2, 3):
        pl = rng.integers(350, 500, size=(h, w), dtype=np.uint16)
        sel = np.arange(ch - 1, n_beads, 3)
        xi = np.rint(xy[sel, 0]).astype(int)
        yi = np.rint(xy[sel, 1]).astype(int)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                pl[yi + dy, xi + dx] = 9500
        raw[ch] = pl

    read_calls = []

    def reader(ch_idx: int) -> np.ndarray:
        read_calls.append(ch_idx)
        return raw[ch_idx]

    lazy_single = _LazyPlaneSequence(reader, [1, 2, 3])
    l_full, d_full, u_full = hv8.score_cycle_v9_logits(
        lazy_single, xy, return_dead_mask=True, return_unc=True
    )

    monkeypatch.setattr(hv8, "_available_headroom_bytes", lambda: 512 * 1024)
    lazy_stripped = _LazyPlaneSequence(reader, [1, 2, 3])
    gc_strip: dict = {}
    l_strip, d_strip, u_strip = hv8.score_cycle_v9_logits(
        lazy_stripped, xy, return_dead_mask=True, return_unc=True, geom_cache=gc_strip
    )
    assert any(isinstance(k, tuple) and k[0] == "v8_dyn_strips" for k in gc_strip)
    assert l_strip.shape == (n_beads, 3)
    assert np.array_equal(d_strip, d_full)
    agree = float(np.mean(np.argmax(l_strip, axis=1) == np.argmax(l_full, axis=1)))
    assert agree >= 0.99
    assert u_strip[0].shape == u_full[0].shape
    assert u_strip[1].shape == u_full[1].shape

