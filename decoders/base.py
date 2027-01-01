"""Modular bead decoding strategy and post-run filter contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DecoderParam:
    """Declarative parameter definition for a registered decoder."""

    name: str
    label: str
    kind: str  # "choice" | "float" | "int" | "bool" | "str"
    default: Any
    choices: tuple[tuple[str, Any], ...] = ()
    tooltip: str = ""
    advanced: bool = False
    min_value: Optional[float] = None
    max_value: Optional[float] = None


class PostFilter(Protocol):
    """Unified post-run strictness tuning interface for any decoder.

    Both StarDist+Voronoi ensemble ratio sweeps and Heuristic lr_v9 Stage-2
    abstention threshold sweeps implement this protocol so the GUI's
    Lower Invalid / Lower Filter / Reset controls remain algorithm-agnostic.
    """

    name: str
    reset_label: str
    step: float
    default_value: float
    applied_value: Optional[float]
    selected_value: Optional[float]
    sweep_stats: pd.DataFrame

    def apply(self, value: float) -> pd.DataFrame: ...

    def reset(self) -> pd.DataFrame: ...

    def step_stricter(self, current: Optional[float] = None) -> float: ...

    def step_permissive(self, current: Optional[float] = None) -> float: ...


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    clipped = np.clip(arr, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


@dataclass
class HeuristicAbstainPostFilter:
    """Instant post-run strictness filter for heuristic classifiers (e.g. lr_v9).

    Masks beads whose Stage-2 abstention score falls below ``threshold`` without
    re-running feature extraction or inference.
    """

    raw_beads: pd.DataFrame
    abstain_scores: np.ndarray
    alive_mask: np.ndarray
    default_threshold: float
    invalid_value: int = 255
    step: float = 0.25
    name: str = "Abstain Threshold"
    reset_label: str = "Reset Filter"
    applied_value: Optional[float] = None
    selected_value: Optional[float] = None
    sweep_stats: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __post_init__(self) -> None:
        self.abstain_scores = np.asarray(self.abstain_scores, dtype=np.float32)
        self.alive_mask = np.asarray(self.alive_mask, dtype=bool)
        if self.applied_value is None:
            self.applied_value = float(self.default_threshold)
        if self.selected_value is None:
            self.selected_value = float(self.applied_value)
        if self.sweep_stats.empty:
            self.sweep_stats = self.compute_sweep_stats()

    @property
    def cycle_columns(self) -> list[str]:
        return [
            col
            for col in self.raw_beads.columns
            if col.startswith("cy") and col[2:].isdigit()
        ]

    def build_beads(self, threshold: float) -> pd.DataFrame:
        thr = float(threshold)
        out = self.raw_beads.copy()
        n = len(out)
        if n == 0:
            if "bead_confidence" not in out.columns:
                out["bead_confidence"] = np.zeros((0,), dtype=np.float32)
            return out
        keep = self.alive_mask & (self.abstain_scores >= thr)
        for col in self.cycle_columns:
            vals = out[col].to_numpy(dtype=np.uint16, copy=True)
            vals[~keep] = np.uint16(self.invalid_value)
            out[col] = vals
            conf_col = f"{col}_confidence"
            if conf_col in out.columns:
                confs = out[conf_col].to_numpy(dtype=np.float32, copy=True)
                confs[~keep] = np.float32(0.0)
                out[conf_col] = confs
        bead_conf = np.where(
            self.alive_mask, _sigmoid_f32(self.abstain_scores), np.float32(0.0)
        ).astype(np.float32)
        out["bead_confidence"] = bead_conf
        return out

    def apply(self, value: float) -> pd.DataFrame:
        thr = round(float(value), 4)
        beads = self.build_beads(thr)
        self.applied_value = thr
        self.selected_value = thr
        return beads

    def reset(self) -> pd.DataFrame:
        return self.apply(self.default_threshold)

    def step_stricter(self, current: Optional[float] = None) -> float:
        base = (
            float(current)
            if current is not None
            else float(
                self.applied_value
                if self.applied_value is not None
                else self.default_threshold
            )
        )
        return round(base + float(self.step), 4)

    def step_permissive(self, current: Optional[float] = None) -> float:
        base = (
            float(current)
            if current is not None
            else float(
                self.applied_value
                if self.applied_value is not None
                else self.default_threshold
            )
        )
        return round(base - float(self.step), 4)

    def compute_sweep_stats(
        self, n_steps_each_side: int = 4
    ) -> pd.DataFrame:
        import image_processing

        if len(self.raw_beads) == 0:
            return pd.DataFrame(
                columns=["ratio", "valid_pct", "invalid_pct", "filtered_pct"]
            )
        offsets = np.arange(-n_steps_each_side, n_steps_each_side + 1, dtype=np.float64)
        thresholds = [
            round(float(self.default_threshold) + float(k) * float(self.step), 4)
            for k in offsets
        ]
        rows = []
        for thr in thresholds:
            beads = self.build_beads(thr)
            metrics = image_processing._compute_ensemble_preview_metrics(beads)
            rows.append(
                {
                    "ratio": float(thr),
                    "total": metrics["total"],
                    "valid": metrics["valid"],
                    "valid_pct": metrics["valid_pct"],
                    "invalid_count": metrics["invalid_count"],
                    "invalid_pct": metrics["invalid_pct"],
                    "filtered_count": metrics["filtered_count"],
                    "filtered_pct": metrics["filtered_pct"],
                    "mean_beads_per_protein": metrics["mean_beads_per_protein"],
                    "invalid_error_percentage": metrics["invalid_error_percentage"],
                }
            )
        return pd.DataFrame(rows)


@dataclass
class VoronoiPostFilter:
    """Post-run filter adapter for the existing StarDist + Voronoi ensemble cache."""

    pre_ensemble_beads: pd.DataFrame
    ensemble_cache: dict[str, Any]
    sweep_stats: pd.DataFrame
    default_value: float = 1.0
    step: float = 0.05
    name: str = "Ensemble Ratio"
    reset_label: str = "Min Invalid"
    applied_value: Optional[float] = None
    selected_value: Optional[float] = None

    def __post_init__(self) -> None:
        if self.selected_value is None:
            if self.applied_value is not None:
                self.selected_value = float(self.applied_value)
            elif not self.sweep_stats.empty and "ratio" in self.sweep_stats.columns:
                self.selected_value = float(self.sweep_stats.iloc[0]["ratio"])

    def apply(self, value: float) -> pd.DataFrame:
        import image_processing

        ratio = round(float(value), 2)
        ensembled = image_processing.build_ensembled_beads_from_cache(
            pre_ensemble_beads=self.pre_ensemble_beads,
            ensemble_cache=self.ensemble_cache,
            ratio=ratio,
        )
        self.applied_value = ratio
        self.selected_value = ratio
        return ensembled

    def reset(self) -> pd.DataFrame:
        self.applied_value = None
        if not self.sweep_stats.empty and "ratio" in self.sweep_stats.columns:
            self.selected_value = float(self.sweep_stats.iloc[0]["ratio"])
        else:
            self.selected_value = None
        return self.pre_ensemble_beads.copy()

    def step_stricter(self, current: Optional[float] = None) -> float:
        base = self._resolve_base(current)
        return round(base + float(self.step), 2)

    def step_permissive(self, current: Optional[float] = None) -> float:
        base = self._resolve_base(current)
        return round(base - float(self.step), 2)

    def _resolve_base(self, current: Optional[float]) -> float:
        if current is not None:
            return float(current)
        if self.applied_value is not None:
            return float(self.applied_value)
        if self.selected_value is not None:
            return float(self.selected_value)
        return float(self.default_value)


DecoderRunner = Callable[..., Optional[dict[str, Any]]]


@dataclass(frozen=True)
class DecoderSpec:
    """Registration descriptor for a pluggable bead decoding algorithm."""

    id: str
    display_name: str
    description: str
    eta_mode: str
    lazy_tifs: bool
    params: tuple[DecoderParam, ...]
    runner: DecoderRunner

    def default_params(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def run(
        self,
        brightfield: np.ndarray,
        tifs: list[Any],
        max_size: int,
        params: Optional[dict[str, Any]] = None,
        *,
        signal_to_noise_cutoff: float = 0.1,
        progress_callback=None,
        progress_units_callback=None,
        is_running_callback=None,
    ) -> Optional[dict[str, Any]]:
        merged = self.default_params()
        if params:
            merged.update(params)
        return self.runner(
            brightfield=brightfield,
            tifs=tifs,
            max_size=max_size,
            params=merged,
            signal_to_noise_cutoff=signal_to_noise_cutoff,
            progress_callback=progress_callback,
            progress_units_callback=progress_units_callback,
            is_running_callback=is_running_callback,
        )
