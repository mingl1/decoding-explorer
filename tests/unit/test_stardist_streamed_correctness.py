import gc
import time
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile

import image_processing
from model.file_item import FileItem, MetaData


def _offsets_frame(bead_df, layers):
    return image_processing.assign_beads_labels_with_prob_patch3x3_fallback(
        bead_df,
        layers,
        invalid_value=0,
        min_patch_prob=None,
        center_vs_patch_margin=0.01,
        min_center_prob=0.35,
        min_patch_support=2,
        min_prob_margin=0,
    )


def _one_layer_frame(bead_df, layers):
    out = bead_df.copy()
    xs0 = np.rint(out["x"].to_numpy()).astype(np.int32)
    ys0 = np.rint(out["y"].to_numpy()).astype(np.int32)
    dx, dy = image_processing._patch_sample_offsets()
    for cycle_index, cycle_layers in enumerate(layers):
        for layer_index, layer in enumerate(cycle_layers):
            image_processing._assign_one_label_layer(
                out,
                layer["lbl"],
                layer["prob_lut"],
                xs0,
                ys0,
                dx,
                dy,
                f"cy{cycle_index}_{layer_index}",
                f"cy{cycle_index}_{layer_index}_prob",
                0.35,
                None,
                2,
                0,
                0.01,
                0,
                200_000,
            )
    return out


def test_one_layer_sampler_matches_all_at_once_assignment_including_fallback():
    lbl = np.zeros((24, 24), dtype=np.int32)
    lbl[10, 10] = 3
    lbl[4:7, 4:7] = 4
    lbl[5, 5] = 0
    other = np.zeros((24, 24), dtype=np.int32)
    other[10, 10] = 1
    other[18, 18] = 2
    prob_lut = np.array([0.0, 0.2, 0.7, 0.9, 0.8], dtype=np.float32)
    layers = [
        [
            {"lbl": lbl, "prob_lut": prob_lut},
            {"lbl": other, "prob_lut": prob_lut},
        ]
    ]
    beads = pd.DataFrame({"x": [10.0, 5.0, 18.0], "y": [10.0, 5.0, 18.0]})

    all_at_once = _offsets_frame(beads, layers)
    streamed = _one_layer_frame(beads, layers)

    pd.testing.assert_frame_equal(streamed, all_at_once, check_exact=True)

    enforced_all = image_processing.enforce_single_layer_per_cycle(
        all_at_once, num_cycles=1, num_layers=2, min_prob=0, invalid_value=0
    )
    enforced_stream = image_processing.enforce_single_layer_per_cycle(
        streamed, num_cycles=1, num_layers=2, min_prob=0, invalid_value=0
    )
    resolved_all = image_processing.resolve_layers_to_cycles(
        enforced_all, num_cycles=1, num_layers=2
    )
    resolved_stream = image_processing.resolve_layers_to_cycles(
        enforced_stream, num_cycles=1, num_layers=2
    )
    pd.testing.assert_frame_equal(resolved_stream, resolved_all, check_exact=True)
    assert streamed.loc[1, "cy0_0"] == 4
    assert streamed.loc[0, "cy0_0"] == 3


def _prob_details(prob_by_id):
    count = max(prob_by_id)
    probs = np.zeros(count, dtype=np.float32)
    for object_id, prob in prob_by_id.items():
        probs[object_id - 1] = prob
    return {"prob": probs}


def _queue_predict(queue):
    def predict(model, img, **kwargs):
        labels, details = queue.pop(0)
        return labels, details, 1, 1

    return predict


def _cycle(max_size, paint):
    image = np.zeros((3, max_size, max_size), dtype=np.uint16)
    paint(image)
    metadata = MetaData(max_size=max_size, reference_channel=0)
    return image, metadata


def _reference_beads(bead_df, images, metadata, labels, max_size):
    assigned = image_processing.assign_beads_labels_with_prob_patch3x3_fallback(
        bead_df,
        labels,
        invalid_value=0,
        min_patch_prob=None,
        center_vs_patch_margin=0.01,
        min_center_prob=0.35,
        min_patch_support=21,
        min_prob_margin=0,
    )
    enforced = image_processing.enforce_single_layer_per_cycle(
        assigned,
        num_cycles=len(metadata),
        num_layers=len(metadata[0].flors_layers),
        min_prob=0,
        invalid_value=0,
    )
    pre = image_processing.resolve_layers_to_cycles(
        enforced,
        num_cycles=len(metadata),
        num_layers=len(metadata[0].flors_layers),
    )
    cache = image_processing._compute_voronoi_ensemble_cache(
        bead_df=pre,
        cycles=images,
        metadata_list=metadata,
        max_size=max_size,
        min_assigned_value=image_processing.DEFAULT_VORONOI_MIN_ASSIGNED_VALUE,
    )
    sweep = image_processing.compute_ensemble_sweep_stats(
        pre_ensemble_beads=pre,
        ensemble_cache=cache,
        start=1.0,
        end=1.0,
        step=0.05,
    )
    ratio = 1.0 if sweep.empty else float(sweep.iloc[0]["ratio"])
    return image_processing.build_ensembled_beads_from_cache(pre, cache, ratio)


def test_streamed_two_cycle_beads_match_all_at_once_assignment(monkeypatch):
    max_size = 40

    def paint(image):
        image[:] = 10

    image0, metadata0 = _cycle(max_size, paint)
    image1, metadata1 = _cycle(max_size, paint)
    for metadata in (metadata0, metadata1):
        metadata.flors_layers = [1, 2]
    empty = np.zeros((max_size, max_size), dtype=np.int32)
    first = empty.copy()
    first[20, 20] = 1
    first[28:33, 28:33] = 4
    first[30, 30] = 0
    second = empty.copy()
    second[20, 20] = 2
    second[28:33, 28:33] = 5
    second[30, 30] = 0
    labels = [
        [
            {
                "lbl": first,
                "prob_lut": np.array([0, 0.91, 0, 0, 0.81], dtype=np.float32),
            },
            {"lbl": empty, "prob_lut": np.array([0], dtype=np.float32)},
        ],
        [
            {"lbl": empty, "prob_lut": np.array([0], dtype=np.float32)},
            {
                "lbl": second,
                "prob_lut": np.array([0, 0, 0.71, 0, 0, 0.61], dtype=np.float32),
            },
        ],
    ]
    queued = [
        (first, _prob_details({1: 0.91, 4: 0.81})),
        (empty, {"prob": np.zeros(0, dtype=np.float32)}),
        (empty, {"prob": np.zeros(0, dtype=np.float32)}),
        (second, _prob_details({2: 0.71, 5: 0.61})),
    ]

    monkeypatch.setattr(
        image_processing,
        "beadfinding",
        lambda *args, **kwargs: np.array([[20, 20], [30, 30]], dtype=np.float32),
    )
    monkeypatch.setattr(image_processing, "load_custom_model", lambda model_dir: object())
    monkeypatch.setattr(
        image_processing,
        "_predict_instances_with_generator",
        _queue_predict(queued),
    )
    tifs = [
        (image0, SimpleNamespace(metadata=metadata0)),
        (image1, SimpleNamespace(metadata=metadata1)),
    ]
    results = image_processing.process_beads(
        brightfield=np.zeros((max_size, max_size), dtype=np.uint16),
        tifs=tifs,
        max_size=max_size,
        signal_to_noise_cutoff=0.1,
        use_stardist=True,
        model_name="model_5_400epoch",
        ensemble_ratio_end=1.0,
    )
    beads = np.unique(np.array([[20, 20], [30, 30]], dtype=np.float32), axis=0)
    bead_df = pd.DataFrame(beads, columns=["x", "y"], dtype=np.float32)
    bead_df = bead_df.query("10 <= x < @max_size-10 and 10 <= y < @max_size-10")
    reference = _reference_beads(
        bead_df,
        [image0, image1],
        [metadata0, metadata1],
        labels,
        max_size,
    )
    pd.testing.assert_frame_equal(
        results["beads"].reset_index(drop=True),
        reference.reset_index(drop=True),
        check_exact=True,
    )
    assert results["cycles"] == {}
    assert len(results["stardist_calls"]) == len(results["beads"])
    assert {"cy0", "cy0_confidence", "cy0_p0", "cy1", "cy1_confidence"}.issubset(
        results["stardist_calls"].columns
    )
    assert results["voronoi_calls"] is not None
    assert {"cy0", "cy0_margin", "cy0_intensity", "cy0_i0"}.issubset(
        results["voronoi_calls"].columns
    )


def test_streamed_three_cycle_voronoi_fills_cy2_only_above_threshold(monkeypatch):
    max_size = 64

    def paint(image):
        image[1, :, :32] = 1000

    cycles = [_cycle(max_size, paint) for _ in range(3)]
    for image, metadata in cycles:
        metadata.flors_layers = [1, 2]
    empty = np.zeros((max_size, max_size), dtype=np.int32)
    queued = [(empty, {"prob": np.zeros(0, dtype=np.float32)}) for _ in range(6)]
    monkeypatch.setattr(
        image_processing,
        "beadfinding",
        lambda *args, **kwargs: np.array([[20, 32], [48, 32]], dtype=np.float32),
    )
    monkeypatch.setattr(image_processing, "load_custom_model", lambda model_dir: object())
    monkeypatch.setattr(
        image_processing,
        "_predict_instances_with_generator",
        _queue_predict(queued),
    )
    results = image_processing.process_beads(
        brightfield=np.zeros((max_size, max_size), dtype=np.uint16),
        tifs=[(image, SimpleNamespace(metadata=metadata)) for image, metadata in cycles],
        max_size=max_size,
        signal_to_noise_cutoff=0.1,
        use_stardist=True,
        model_name="model_5_400epoch",
        ensemble_ratio_end=1.0,
    )
    beads = results["beads"].sort_values("x").reset_index(drop=True)
    assert beads["cy0"].tolist() == [0, 255]
    assert beads["cy1"].tolist() == [0, 255]
    assert beads["cy2"].tolist() == [0, 255]
    assert results["cycles"] == {}
    calls = results["voronoi_calls"].sort_values("x").reset_index(drop=True)
    assert calls["cy0"].tolist() == [0, 255]
    assert calls["cy2"].tolist() == [0, 255]
    assert calls.loc[0, "cy0_intensity"] > 0
    assert results["stardist_calls"]["cy0"].tolist() == [255, 255]


def _centroids_and_probs(labels, details):
    points = details.get("points") if isinstance(details, dict) else None
    probs = np.asarray(details.get("prob", []), dtype=np.float32) if isinstance(details, dict) else np.array([])
    if points is not None and len(points) > 0:
        return np.asarray(points, dtype=np.float32), probs
    found = []
    found_probs = []
    for object_id in range(1, int(labels.max()) + 1):
        ys, xs = np.nonzero(labels == object_id)
        if len(ys) == 0:
            continue
        found.append((float(ys.mean()), float(xs.mean())))
        if object_id - 1 < len(probs):
            found_probs.append(float(probs[object_id - 1]))
    return np.asarray(found, dtype=np.float32), np.asarray(found_probs, dtype=np.float32)


def test_sparse_and_dense_predictors_agree_on_bright_disks():
    model_dir = "assets/model_5_400epoch"
    try:
        model = image_processing.load_custom_model(model_dir)
    except Exception as exc:
        pytest.importorskip("tensorflow")
        pytest.skip(f"StarDist weights could not be loaded: {exc}")
    image = np.zeros((96, 96), dtype=np.float32)
    yy, xx = np.ogrid[:96, :96]
    for center_y, center_x in ((24, 24), (30, 70), (72, 40)):
        image[(yy - center_y) ** 2 + (xx - center_x) ** 2 <= 9] = 1.0
    normalized = image_processing._normalize_fluorescence_plane(image)
    dense_labels, dense_details, _, _ = image_processing._predict_instances_dense_then_nms(
        model=model,
        img=normalized,
        prob_thresh=0.1,
        nms_thresh=0.1,
        resolved_tiles=(1, 1),
        expected_tiles=1,
        scale=None,
        progress_units_callback=None,
        progress_stage=None,
        progress_done_offset=0,
        progress_total_units=None,
        progress_message_callback=None,
        nms_message=None,
    )
    sparse_labels, sparse_details, _, _ = image_processing._predict_instances_sparse_generator(
        model=model,
        img=normalized,
        prob_thresh=0.1,
        nms_thresh=0.1,
        resolved_tiles=(1, 1),
        expected_tiles=1,
    )
    dense_points, dense_probs = _centroids_and_probs(dense_labels, dense_details)
    sparse_points, sparse_probs = _centroids_and_probs(sparse_labels, sparse_details)
    assert len(dense_points) == len(sparse_points)
    assert len(dense_points) >= 1
    used = np.zeros(len(sparse_points), dtype=bool)
    for index, point in enumerate(dense_points):
        distance = np.linalg.norm(sparse_points - point, axis=1)
        distance[used] = np.inf
        match = int(np.argmin(distance))
        assert distance[match] <= 1.0
        assert np.isclose(dense_probs[index], sparse_probs[match])
        used[match] = True


def _write_cycle(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((3, size, size), dtype=np.uint16)
    image[1, size // 4, size // 4] = 100
    tifffile.imwrite(path, image, photometric="minisblack", metadata={"axes": "CYX"})
    item = FileItem(path=str(path), metadata=MetaData(max_size=size, reference_channel=0))
    item.shape = image.shape
    return item


def _run_streamed(monkeypatch, tmp_path, cycles, size):
    items = []
    for index in range(cycles):
        items.append(_write_cycle(tmp_path / f"cy{index}.tif", size))

    def predict(model, img, **kwargs):
        gc.collect()
        payload = bytearray(int(np.prod(img.shape)))
        labels = np.zeros(img.shape[:2], dtype=np.int32)
        return labels, {"prob": np.zeros(0, dtype=np.float32), "_payload": payload}, 1, 1

    monkeypatch.setattr(
        image_processing,
        "beadfinding",
        lambda *args, **kwargs: np.array([[80, 80], [400, 400]], dtype=np.float32),
    )
    monkeypatch.setattr(image_processing, "load_custom_model", lambda model_dir: object())
    monkeypatch.setattr(image_processing, "_predict_instances_with_generator", predict)
    tracemalloc.start()
    started = time.perf_counter()
    image_processing.process_beads(
        brightfield=np.zeros((size, size), dtype=np.uint16),
        tifs=items,
        max_size=size,
        signal_to_noise_cutoff=0.1,
        use_stardist=True,
        model_name="model_5_400epoch",
        ensemble_ratio_end=1.0,
    )
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, peak


@pytest.mark.benchmark
def test_streamed_label_maps_do_not_scale_with_cycle_count(monkeypatch, tmp_path):
    size = 512
    seconds_3, peak_3 = _run_streamed(monkeypatch, tmp_path / "three", 3, size)
    seconds_16, peak_16 = _run_streamed(monkeypatch, tmp_path / "sixteen", 16, size)
    assert peak_16 < 3 * peak_3, (
        f"3-cycle {seconds_3:.3f}s peak {peak_3}; "
        f"16-cycle {seconds_16:.3f}s peak {peak_16}"
    )
