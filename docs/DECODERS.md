# Modular Decoder Architecture

Bead decoding in `Decoding-Explorer` is decoupled from the PyQt6 GUI via the `decoders/` package so new algorithms (for example `lr_v10` or an ONNX/PyTorch classifier) can be added without modifying `view/` or `viewmodel/`.

> For an interactive visual explanation of the default `lr_v9` algorithm and full-field benchmarks, see https://decoding-optimization-explainer.vercel.app.

---

## Data Flow

```text
DecodingWorkflowPanel (Decoder dropdown + auto-built options page)
        │  get_decoder_selection() -> (decoder_id, decoder_params)
        ▼
MainWindow.start_bead_generation()
        │
        ▼
FileManagerVM.generate_beads(assignments, decoder_id=..., decoder_params=...)
        │
        ▼
viewmodel/tasks.py :: bead_generation_task()
        │  spec = decoders.get_decoder(decoder_id)
        │  BeadEtaEstimator(mode=spec.eta_mode)
        │  spec.run(ref_bf, tifs, max_size, params, ...)
        ▼
Result dict  ──► FileItem.beads
             ──► FileItem.post_filter (optional PostFilter instance)
        │
        ▼
Summary Tab ("Lower Invalid" / "Reset Filter" / "Lower Filter")
        │  delegates to FileItem.post_filter.apply(...) / reset()
        ▼
ExportSelectionDialog -> image_processing.build_bead_export_frame()
```

---

## Core Contracts (`decoders/base.py`)

### 1. `DecoderSpec` & `DecoderParam`

Each registered decoder provides:

- `id`: unique machine identifier (e.g. `"heuristic_lr_v9"`).
- `display_name`: label shown in the GUI **Decoder** dropdown.
- `description`: short one-line summary displayed under the dropdown.
- `eta_mode`: `"heuristic"`, `"stardist"`, or `"legacy"` (selects stage order and priors in `viewmodel/bead_eta_estimator.py`).
- `lazy_tifs`: `True` to pass `FileItem` objects for channel-at-a-time streaming, or `False` to eagerly load full stacks.
- `params`: `tuple[DecoderParam, ...]` (`kind`: `"choice"`, `"bool"`, `"float"`, `"int"`, `"str"`). `DecodingWorkflowPanel._build_param_options_page()` automatically turns these into Qt widgets and parses them back into a `dict` at run time.
- `runner`: callable accepting `(brightfield, tifs, max_size, params, signal_to_noise_cutoff, progress_callback, progress_units_callback, is_running_callback)` and returning a result `dict` (or `None` if cancelled).

### 2. `PostFilter` Protocol

If a decoder supports post-run strictness tuning without re-running inference, return a `PostFilter` instance under `result["post_filter"]`:

```python
class PostFilter(Protocol):
    name: str
    reset_label: str
    step: float
    default_value: float
    applied_value: Optional[float]
    selected_value: Optional[float]
    sweep_stats: pd.DataFrame  # columns: ratio, valid_pct, invalid_pct, filtered_pct

    def apply(self, value: float) -> pd.DataFrame: ...
    def reset(self) -> pd.DataFrame: ...
    def step_stricter(self, current: Optional[float] = None) -> float: ...
    def step_permissive(self, current: Optional[float] = None) -> float: ...
```

Built-in adapters:

- **`HeuristicAbstainPostFilter`**: holds raw pre-filter `cyN` / `cyN_confidence` calls, `abstain_scores`, and `alive_mask`. Clicking **Lower Invalid** (`+0.25`) or **Lower Filter** (`-0.25`) re-masks filtered beads (`255`) in milliseconds; **Reset Filter** restores the calibrated preset threshold.
- **`VoronoiPostFilter`**: wraps StarDist's `pre_ensemble_beads` and `ensemble_cache` (`step=0.05`); **Min Invalid** reverts to pre-ensemble StarDist calls.

---

## Output DataFrame Contract

Every decoder must return `result["beads"]` as a `pandas.DataFrame` containing:

| Column | Required | Type | Meaning |
| --- | --- | --- | --- |
| `x`, `y` | Yes | `float32` | Bead center pixel coordinates |
| `cy0`, `cy1`, … | Yes | `uint16` / `int` | Winning fluorescence channel index per cycle (`255` = filtered) |
| `cy0_confidence`, … | Recommended | `float32` | Per-cycle confidence score (`0.0` when filtered) |
| `bead_confidence` | Optional | `float32` | Overall calibrated `[0, 1]` correctness probability (included in **Comprehensive** export when present) |

Downstream features — protein-key statistics, `ROIInspector`, bead cropping, and **Ready / Comprehensive** export — depend only on this schema.

---

## Registering a New Decoder

```python
from decoders import DecoderParam, DecoderSpec, register_decoder

def run_my_decoder(
    *,
    brightfield,
    tifs,
    max_size,
    params,
    signal_to_noise_cutoff=0.1,
    progress_callback=None,
    progress_units_callback=None,
    is_running_callback=None,
):
    # 1. Detect bead centers (or reuse image_processing.beadfinding)
    # 2. Decode per-cycle colors and confidence scores
    # 3. Return standardized result dict (optionally with "post_filter")
    return {
        "beads": beads_df,
        "post_resolution_beads": beads_df,
        "pre_ensemble_beads": beads_df,
        "ensemble_cache": None,
        "ensemble_sweep_stats": pd.DataFrame(),
        "ensemble_ratio_applied": None,
        "post_filter": None,
        "cycles": {},
        "labeled_image": np.zeros(brightfield.shape, dtype=np.uint16),
        "decoder_id": "my_decoder_v1",
    }

register_decoder(
    DecoderSpec(
        id="my_decoder_v1",
        display_name="My Decoder v1",
        description="Custom experimental bead classifier.",
        eta_mode="heuristic",
        lazy_tifs=True,
        params=(
            DecoderParam(
                name="threshold",
                label="Confidence Threshold",
                kind="float",
                default=0.8,
                min_value=0.0,
                max_value=1.0,
            ),
        ),
        runner=run_my_decoder,
    )
)
```

For bundled model weights, place JSON/weight files under `assets/decoders/` and resolve them relative to `sys._MEIPASS` when frozen by PyInstaller (see `_resolve_model_json()` in `heuristic_v8.py`).
