"""Built-in decoder registrations (Heuristic lr_v9, StarDist+Voronoi, Legacy)."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

import image_processing
from decoders.base import (
    DecoderParam,
    DecoderSpec,
    HeuristicAbstainPostFilter,
    VoronoiPostFilter,
)

HEURISTIC_STRICTNESS_PRESETS: tuple[tuple[str, str], ...] = (
    ("Balanced (Recommended)", "balanced"),
    ("Strict (Lower Invalid)", "strict"),
    ("More Beads (Lower Filtered)", "more_beads"),
    ("Permissive (Max Beads)", "permissive"),
)

_PRESET_TO_MODEL_KEY = {
    "balanced": "thr_705",
    "strict": "thr_747",
    "more_beads": "thr_650",
    "permissive": "thr_600",
}


def resolve_heuristic_threshold(
    backend: str = "lr_v9",
    strictness: str = "balanced",
    explicit_threshold: Optional[float] = None,
) -> float:
    if explicit_threshold is not None:
        return float(explicit_threshold)
    from heuristic_v8 import load_v8_model

    model = load_v8_model(backend)
    key = _PRESET_TO_MODEL_KEY.get(str(strictness), "thr_705")
    return float(model.get(key, model["thr_705"]))


def _coerce_area_multiplier(value: Any, default: float = 1.8) -> float:
    try:
        parsed = float(value)
        return parsed if parsed > 0 else default
    except (TypeError, ValueError):
        return default


def _run_heuristic_lr_v9(
    *,
    brightfield,
    tifs,
    max_size: int,
    params: dict[str, Any],
    signal_to_noise_cutoff: float = 0.1,
    progress_callback=None,
    progress_units_callback=None,
    is_running_callback=None,
) -> Optional[dict[str, Any]]:
    backend = str(params.get("backend", "lr_v9"))
    strictness = str(params.get("strictness", "balanced"))
    explicit_thr = params.get("abstain_threshold", None)
    threshold = resolve_heuristic_threshold(
        backend=backend, strictness=strictness, explicit_threshold=explicit_thr
    )
    area_multiplier = _coerce_area_multiplier(params.get("area_multiplier", 1.8))

    results = image_processing.process_beads(
        brightfield,
        tifs,
        max_size=max_size,
        signal_to_noise_cutoff=signal_to_noise_cutoff,
        progress_callback=progress_callback,
        progress_units_callback=progress_units_callback,
        is_running_callback=is_running_callback,
        use_stardist=True,
        area_multiplier=area_multiplier,
        color_assignment_mode="heuristic",
        heuristic_abstain_threshold=threshold,
        skip_voronoi_ensemble=True,
    )
    if results is None:
        return None

    pf_data = results.get("post_filter_data")
    if isinstance(pf_data, dict) and "raw_beads" in pf_data:
        post_filter = HeuristicAbstainPostFilter(
            raw_beads=pf_data["raw_beads"],
            abstain_scores=pf_data["abstain_scores"],
            alive_mask=pf_data["alive_mask"],
            default_threshold=float(pf_data.get("default_threshold", threshold)),
        )
        results["post_filter"] = post_filter
        results["ensemble_sweep_stats"] = post_filter.sweep_stats
        results["ensemble_ratio_applied"] = post_filter.applied_value
    results["decoder_id"] = "heuristic_lr_v9"
    return results


def _run_stardist_voronoi(
    *,
    brightfield,
    tifs,
    max_size: int,
    params: dict[str, Any],
    signal_to_noise_cutoff: float = 0.1,
    progress_callback=None,
    progress_units_callback=None,
    is_running_callback=None,
) -> Optional[dict[str, Any]]:
    model_name = str(params.get("model_name", "model_5_400epoch"))
    use_guess_tiles = bool(params.get("stardist_use_guess_tiles", True))
    n_tiles = max(int(params.get("stardist_n_tiles", 1)), 1)
    use_bead_centers = bool(params.get("use_stardist_bead_centers", False))
    area_multiplier = _coerce_area_multiplier(params.get("area_multiplier", 1.8))
    ratio_start = float(
        params.get("ensemble_ratio_start", image_processing.DEFAULT_ENSEMBLE_RATIO_START)
    )
    ratio_end = float(
        params.get("ensemble_ratio_end", image_processing.DEFAULT_ENSEMBLE_RATIO_END)
    )
    ratio_step = float(
        params.get("ensemble_ratio_step", image_processing.DEFAULT_ENSEMBLE_RATIO_STEP)
    )
    min_cell_probability = max(0.0, float(params.get("min_cell_probability", 0.0)))
    voronoi_min_intensity = max(0.0, float(params.get("voronoi_min_intensity", 0.0)))

    results = image_processing.process_beads(
        brightfield,
        tifs,
        max_size=max_size,
        signal_to_noise_cutoff=signal_to_noise_cutoff,
        progress_callback=progress_callback,
        progress_units_callback=progress_units_callback,
        is_running_callback=is_running_callback,
        use_stardist=True,
        model_name=model_name,
        stardist_use_guess_tiles=use_guess_tiles,
        stardist_n_tiles=n_tiles,
        use_stardist_bead_centers=use_bead_centers,
        area_multiplier=area_multiplier,
        ensemble_ratio_start=ratio_start,
        ensemble_ratio_end=ratio_end,
        ensemble_ratio_step=ratio_step,
        min_cell_probability=min_cell_probability,
        voronoi_min_intensity=voronoi_min_intensity,
    )
    if results is None:
        return None

    pre_ensemble = results.get("pre_ensemble_beads")
    ensemble_cache = results.get("ensemble_cache")
    sweep_stats = results.get("ensemble_sweep_stats")
    applied_ratio = results.get("ensemble_ratio_applied")
    if isinstance(pre_ensemble, pd.DataFrame) and ensemble_cache is not None:
        results["post_filter"] = VoronoiPostFilter(
            pre_ensemble_beads=pre_ensemble,
            ensemble_cache=ensemble_cache,
            sweep_stats=(
                sweep_stats if isinstance(sweep_stats, pd.DataFrame) else pd.DataFrame()
            ),
            default_value=ratio_start,
            step=ratio_step,
            applied_value=applied_ratio,
            selected_value=applied_ratio,
        )
    results["decoder_id"] = "stardist_voronoi"
    return results


def _run_legacy_watershed(
    *,
    brightfield,
    tifs,
    max_size: int,
    params: dict[str, Any],
    signal_to_noise_cutoff: float = 0.1,
    progress_callback=None,
    progress_units_callback=None,
    is_running_callback=None,
) -> Optional[dict[str, Any]]:
    area_multiplier = _coerce_area_multiplier(params.get("area_multiplier", 1.8))
    results = image_processing.process_beads(
        brightfield,
        tifs,
        max_size=max_size,
        signal_to_noise_cutoff=signal_to_noise_cutoff,
        progress_callback=progress_callback,
        progress_units_callback=progress_units_callback,
        is_running_callback=is_running_callback,
        use_stardist=False,
        area_multiplier=area_multiplier,
    )
    if results is None:
        return None
    results["post_filter"] = None
    results["decoder_id"] = "legacy_watershed"
    return results


BUILTIN_DECODERS: tuple[DecoderSpec, ...] = (
    DecoderSpec(
        id="heuristic_lr_v9",
        display_name="Heuristic lr_v9 (Recommended)",
        description=(
            "Fast physics-based classifier with chromatic alignment, "
            "per-cycle probabilities, and calibrated bead confidence."
        ),
        eta_mode="heuristic",
        lazy_tifs=True,
        params=(
            DecoderParam(
                name="strictness",
                label="Filter Strictness",
                kind="choice",
                default="balanced",
                choices=HEURISTIC_STRICTNESS_PRESETS,
                tooltip=(
                    "Controls the Stage-2 abstention threshold. "
                    "You can also fine-tune it live after generation."
                ),
            ),
            DecoderParam(
                name="area_multiplier",
                label="Area Multiplier",
                kind="float",
                default=1.8,
                advanced=True,
                min_value=0.1,
                tooltip="Brightfield bead-center detection area multiplier.",
            ),
        ),
        runner=_run_heuristic_lr_v9,
    ),
    DecoderSpec(
        id="stardist_voronoi",
        display_name="StarDist + Voronoi",
        description=(
            "Neural StarDist fluorescent segmentation with Voronoi median ensemble."
        ),
        eta_mode="stardist",
        lazy_tifs=True,
        params=(
            DecoderParam(
                name="model_name",
                label="Model Path",
                kind="str",
                default="model_5_400epoch",
            ),
            DecoderParam(
                name="stardist_use_guess_tiles",
                label="Guess Num Tiles for fluorescent layers",
                kind="bool",
                default=True,
            ),
            DecoderParam(
                name="stardist_n_tiles",
                label="StarDist Num Tiles",
                kind="int",
                default=1,
                min_value=1,
            ),
            DecoderParam(
                name="use_stardist_bead_centers",
                label="Use StarDist for bead center detection",
                kind="bool",
                default=False,
                advanced=True,
            ),
            DecoderParam(
                name="area_multiplier",
                label="Area Multiplier",
                kind="float",
                default=1.8,
                advanced=True,
                min_value=0.1,
            ),
            DecoderParam(
                name="min_cell_probability",
                label="StarDist min probability",
                kind="float",
                default=0.0,
                advanced=True,
                min_value=0.0,
                max_value=1.0,
            ),
            DecoderParam(
                name="voronoi_min_intensity",
                label="Voronoi min intensity",
                kind="float",
                default=0.0,
                advanced=True,
                min_value=0.0,
            ),
        ),
        runner=_run_stardist_voronoi,
    ),
    DecoderSpec(
        id="legacy_watershed",
        display_name="Legacy Watershed",
        description="Original brightfield + intensity thresholding pipeline.",
        eta_mode="legacy",
        lazy_tifs=False,
        params=(
            DecoderParam(
                name="area_multiplier",
                label="Area Multiplier",
                kind="float",
                default=1.8,
                advanced=True,
                min_value=0.1,
            ),
        ),
        runner=_run_legacy_watershed,
    ),
)
