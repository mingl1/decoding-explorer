"""Clean lr_v9 cycle color assignment with calibrated confidence & post-filter cache.

Wraps the Numba-accelerated Exact-K 2.0 physics engine (``heuristic_v8``) to:
1. Align per-channel chromatic filter-cube shifts (unsupervised).
2. Score every fluorescence channel per cycle with softmax posterior probabilities
   (``cy{t}_confidence`` in ``[0, 1]``).
3. Run the Stage-2 abstention head to produce a calibrated overall bead correctness
   probability (``bead_confidence = sigmoid(abstain_score)`` in ``[0, 1]``).
4. Optionally return raw pre-filter scores so the GUI can adjust strictness live
   without re-running inference.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from heuristic_v8 import load_v9_model, score_abstain_v9, score_cycle_v9_logits

ProgressCallback = Callable[[str], None]
ProgressUnitsCallback = Callable[[str, int, int], None]
RunningCallback = Callable[[], bool]


class _LazyPlaneSequence:
    def __init__(self, reader: Callable[[int], np.ndarray], flors_layers: list[int]):
        self._reader = reader
        self._layers = [int(ch) for ch in flors_layers]
        self._first_shape: Optional[tuple[int, ...]] = None
        self._cached_zero: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self._layers)

    def __getitem__(self, idx: int) -> np.ndarray:
        if idx == 0 and self._cached_zero is not None:
            return self._cached_zero
        plane = self._reader(self._layers[idx])
        if idx == 0:
            self._first_shape = plane.shape
            self._cached_zero = plane
        return plane

    def __iter__(self):
        for idx, ch in enumerate(self._layers):
            if idx == 0 and self._cached_zero is not None:
                plane = self._cached_zero
                self._cached_zero = None
            else:
                plane = self._reader(ch)
            yield plane
            del plane


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def assign_cycle_colors_lr_v9(
    bead_df: pd.DataFrame,
    plane_readers,
    metadata_list,
    max_size: int,
    *,
    abstain_threshold: Optional[float] = None,
    invalid_value: int = 255,
    progress_callback: Optional[ProgressCallback] = None,
    progress_units_callback: Optional[ProgressUnitsCallback] = None,
    is_running_callback: Optional[RunningCallback] = None,
    return_post_filter_data: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any] | None] | None:
    """Assign per-cycle colors and confidence scores using the lr_v9 classifier."""
    xy = bead_df[["x", "y"]].to_numpy(dtype=np.float64)
    n_beads = len(xy)
    resolved = bead_df[["x", "y"]].copy()

    if abstain_threshold is None:
        abstain_threshold = float(load_v9_model()["thr_705"])
    else:
        abstain_threshold = float(abstain_threshold)

    n_cycles = len(metadata_list)
    geom_cache: dict[str, Any] = {}
    cycle_choice: list[np.ndarray] = []
    cycle_confidence: list[np.ndarray] = []
    cycle_dead: list[Optional[np.ndarray]] = []
    cycle_logits: list[np.ndarray] = []
    cycle_unc: list[Any] = []

    for cycle_index, (reader, metadata) in enumerate(zip(plane_readers, metadata_list)):
        if is_running_callback is not None and not is_running_callback():
            return None
        if progress_callback is not None:
            progress_callback(
                f"Assigning bead colors (cycle {cycle_index + 1}/{n_cycles})"
            )

        flors_layers = metadata.flors_layers
        if flors_layers is None or len(flors_layers) == 0:
            raise ValueError(
                f"Cycle {cycle_index} has no fluorescence layers for lr_v9 assignment."
            )
        planes = _LazyPlaneSequence(reader, flors_layers)
        if is_running_callback is not None and not is_running_callback():
            return None

        chosen = np.full(n_beads, invalid_value, dtype=np.uint16)
        confidence = np.zeros(n_beads, dtype=np.float32)
        dead_mask: Optional[np.ndarray] = None

        if n_beads > 0:
            logits, dead_mask, unc = score_cycle_v9_logits(
                planes,
                xy,
                return_dead_mask=True,
                return_unc=True,
                geom_cache=geom_cache,
            )
            cycle_logits.append(logits)
            cycle_unc.append(unc)

            zm = logits - logits.max(axis=1, keepdims=True)
            ex = np.exp(np.clip(zm, -40.0, 0.0))
            p_max = (ex.max(axis=1) / ex.sum(axis=1)).astype(np.float32)

            best = np.argmax(logits, axis=1)
            keep = np.ones(n_beads, dtype=bool)
            if dead_mask is not None:
                keep &= ~dead_mask
            chosen[keep] = best[keep].astype(np.uint16)
            confidence[keep] = p_max[keep]

        cycle_choice.append(chosen)
        cycle_confidence.append(confidence)
        cycle_dead.append(dead_mask)

        if progress_units_callback is not None:
            progress_units_callback(
                "heuristic_classify", cycle_index + 1, max(n_cycles, 1)
            )

    if is_running_callback is not None and not is_running_callback():
        return None

    post_filter_data: Optional[dict[str, Any]] = None
    bead_confidence = np.zeros(n_beads, dtype=np.float32)

    if cycle_logits and n_beads > 0:
        abstain_scores = score_abstain_v9(cycle_logits, cycle_unc)
        alive = np.ones(n_beads, dtype=bool)
        for dm in cycle_dead:
            if dm is not None:
                alive &= ~dm

        bead_confidence = np.where(
            alive, _sigmoid_f32(abstain_scores), np.float32(0.0)
        ).astype(np.float32)

        if return_post_filter_data:
            raw_beads = bead_df[["x", "y"]].copy()
            for idx, (ch_arr, cf_arr) in enumerate(zip(cycle_choice, cycle_confidence)):
                raw_beads[f"cy{idx}"] = ch_arr.copy()
                raw_beads[f"cy{idx}_confidence"] = cf_arr.copy()
            raw_beads["bead_confidence"] = bead_confidence.copy()
            post_filter_data = {
                "raw_beads": raw_beads,
                "abstain_scores": abstain_scores.astype(np.float32, copy=True),
                "alive_mask": alive.copy(),
                "default_threshold": float(abstain_threshold),
            }

        keep_abs = alive & (abstain_scores >= abstain_threshold)
        for idx, chosen in enumerate(cycle_choice):
            chosen = chosen.copy()
            conf = cycle_confidence[idx].copy()
            chosen[~keep_abs] = invalid_value
            conf[~keep_abs] = 0.0
            cycle_choice[idx] = chosen
            cycle_confidence[idx] = conf

    if cycle_choice:
        complete = np.ones(n_beads, dtype=bool)
        for chosen in cycle_choice:
            complete &= chosen != invalid_value
        for idx, chosen in enumerate(cycle_choice):
            chosen = chosen.copy()
            conf = cycle_confidence[idx].copy()
            chosen[~complete] = invalid_value
            conf[~complete] = 0.0
            cycle_choice[idx] = chosen
            cycle_confidence[idx] = conf

    for idx, chosen in enumerate(cycle_choice):
        resolved[f"cy{idx}"] = chosen
        resolved[f"cy{idx}_confidence"] = cycle_confidence[idx]
    resolved["bead_confidence"] = bead_confidence

    if return_post_filter_data:
        return resolved, post_filter_data
    return resolved
