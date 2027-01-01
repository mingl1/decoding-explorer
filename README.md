# MIST Decoding 3.0 (`Decoding-Explorer`)

Desktop application for aligning multi-cycle bead microscopy images, decoding fluorescence barcodes, inspecting/cropping ROIs, and exporting per-bead color calls with calibrated confidence scores.

The default decoder is **Heuristic `lr_v9`**, a Numba-accelerated physics-based classifier that runs ~21× faster than StarDist + Voronoi while improving valid-bead recovery and reducing protein-count spread. **StarDist + Voronoi** and **Legacy Watershed** remain selectable from the **Decoder** dropdown.

> **Interactive Algorithm & Benchmark Walkthrough:** https://decoding-optimization-explainer.vercel.app
> Visual guide to `lr_v9` (chromatic shift alignment, Exact-K 2.0 bleed subtraction, local PSF modeling, Stage-2 abstention) and full-field benchmarks across 11 slides.

---

## Quick Start

Requires Python `3.10.16–3.10.18` and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies from uv.lock
uv sync

# Launch the GUI
uv run python main.py

# Run the test suite
uv run pytest

# Build the Windows desktop bundle
uv sync --frozen --extra build
uv run --frozen pyinstaller Decoding-Explorer-Windows.spec
```

---

## Controls Glossary

Controls live in the right-hand workflow panel. **Statistics & Export** has a **Summary** tab.

| Control | Section | Default | What It Controls |
| --- | --- | --- | --- |
| Assign Cycles | Dataset | — | Maps each loaded TIFF to Cycle 1 (reference), Cycle 2, …, and optional Protein TIFF |
| Apply shading correction | Align Arrays | On | Runs CLAHE on each cycle's brightfield channel before alignment |
| Align Ch | Align Arrays | `0` | Brightfield channel index used for alignment and bead finding |
| Max Size | Align Arrays | `10000` | Square field size (pixels) |
| Num Tiles | Align Arrays | `10` | Tile grid size for alignment |
| Overlap | Align Arrays | `250` | Tile overlap in pixels |
| NCC Thresh | Align Arrays | `0.70` | Minimum correlation before falling back to ITK registration |
| Auto accept if all cycles above | Align Arrays | Off, `0.70` | Skips alignment preview when every cycle's lowest tile score clears this value |
| **Decoder** | Bead Generation | **Heuristic `lr_v9`** | Selects decoding algorithm (`Heuristic lr_v9`, `StarDist + Voronoi`, `Legacy Watershed`) |
| Filter Strictness | Bead Generation (`lr_v9`) | Balanced | Stage-2 abstention preset (`Balanced`, `Strict`, `More Beads`, `Permissive`) |
| Area Multiplier | Bead Generation | `1.8` | Minimum brightfield object size kept during bead detection |
| Model Path | Bead Generation (`StarDist`) | `model_5_400epoch` | Bundled StarDist model folder |
| Guess Num Tiles | Bead Generation (`StarDist`) | On | Automatically chooses StarDist tile count |
| Use StarDist for bead center detection | Bead Generation (`StarDist`) | Off | Uses StarDist instead of brightfield morphology for bead centers (slower) |
| StarDist min probability | Bead Generation (`StarDist`) | `0.0` | Blank cutoff for `beads_stardist.csv` only |
| Voronoi min intensity | Bead Generation (`StarDist`) | `0.0` | Blank cutoff for `beads_voronoi.csv` only |
| Upload Protein Key | Statistics & Export → Summary | None | Optional CSV/XLSX key for per-protein counts and invalid rate |
| Lower Invalid / Reset Filter (or Min Invalid) / Lower Filter | Statistics & Export → Summary | Auto | Live post-run strictness tuning (instant re-filtering without re-running decoding) |
| Inspect & Crop Beads | Statistics & Export → Summary | — | Opens ROI Inspector to review invalid/filtered beads or draw include/exclude crop ROIs |
| Ready / Comprehensive, CSV / XLSX | Export dialog | Ready, CSV | Output columns and file format for `beads_result` |

**Fixed defaults:** CLAHE clip limit `2.0` (~7 px tiles); alignment contrast 50th–99th percentile; beads within 10 px of image borders removed. For StarDist: fluorescence scaled 1st–99.8th percentile, detection probability `0.1` (`<= 2000 px`) or `0.25` (`> 2000 px`), NMS `0.1`, Voronoi ensemble intensity floor `0.1`.

---

## Input

Load one multi-channel TIFF per cycle and map them with **Assign Cycles**. Cycle 1 is the reference brightfield and `cy0`; Cycle 2 is `cy1`, and so on.

Each image contains a reference brightfield channel (`Align Ch`, default `0`) followed by the fluorescence channels. Color `0` is the first fluorescence channel after the reference. The protein key CSV/XLSX is optional and is only used to compute protein counts and invalid rates in the Summary tab — decoding itself never uses protein keys.

Fluorescence channels are streamed one plane at a time to keep memory usage bounded on large or multi-cycle datasets.

---

## Pipeline

1. **Shading correction.** **Align to Reference** runs **Apply shading correction** on the reference brightfield channel of every cycle (16-bit → 8-bit → CLAHE → 16-bit). Fluorescence planes are untouched.
2. **Alignment.** Brightfields are contrast-stretched and split into tiles. Each tile aligns via optical flow, falling back to feature matching (`< 0.5`) and ITK registration (`< NCC Thresh`). The resulting warp is applied to all channels and cropped to **Max Size**. Enable **Auto accept if all cycles above** to skip the manual preview dialog when every cycle's lowest tile score clears the threshold.
3. **Bead detection.** Bead centers (`x`, `y`) are detected once on the Cycle 1 brightfield using **Area Multiplier** and reused across all cycles. Beads within 10 px of the border are dropped.
4. **Color decoding (pluggable via `Decoder`).**
   - **Heuristic `lr_v9` (Default):**
     1. *Unsupervised chromatic shift alignment:* estimates sub-pixel per-channel filter-cube shifts `(dx, dy)` from isolated bright beads and aligns each plane with `cv2.warpAffine`.
     2. *Local PSF & Exact-K 2.0 bleed subtraction:* fits per-tile radial PSF curves $K_c(r)$ and subtracts neighbor bleed-through across a 29-pixel disk using Numba-compiled kernels.
     3. *Per-cycle probability scoring:* computes channel logits and softmax posterior probabilities (`cyN_confidence` in `[0, 1]`).
     4. *Stage-2 abstention:* combines per-cycle margins with local optical quality features to compute an overall calibrated correctness probability (`bead_confidence` in `[0, 1]`). Beads below the strictness threshold are marked `255` (Filtered).
     - Channel-count agnostic (arbitrary $C$), cycle-count agnostic (arbitrary $T$), and permutation-equivariant.
     - See https://decoding-optimization-explainer.vercel.app for interactive visualizations and full benchmarks.
   - **StarDist + Voronoi:** scores each normalized fluorescence plane with StarDist (`beads_stardist`), computes raw Voronoi cell medians (`beads_voronoi`), and combines single-channel StarDist calls with ratio-thresholded Voronoi rescues (`beads_result`).
   - **Legacy Watershed:** original brightfield + intensity thresholding workflow.

---

## Output Files & Confidence Scores

Export writes `beads_result.csv` (or `.xlsx`). When using **StarDist + Voronoi**, export also writes the unfiltered StarDist and Voronoi call tables.

- `x`, `y`: bead coordinates in pixels.
- `cyN`: winning fluorescence color index (`0`, `1`, …) for cycle `N`, or `255` when filtered/blanked.

### Main Result — `beads_result.csv` / `beads_result.xlsx`

| Export Mode | Columns |
| --- | --- |
| **Ready** | `x`, `y`, `cy0`, `cy1`, … |
| **Comprehensive** (`lr_v9`) | `x`, `y`, `cy0`, `cy1`, …, `cy0_confidence`, `cy1_confidence`, …, `bead_confidence` |
| **Comprehensive** (`StarDist`) | `x`, `y`, `cy0`, `cy1`, …, `cy0_confidence`, `cy1_confidence`, … |

- **`cyN_confidence` (`lr_v9`):** Softmax posterior probability $p_{\max}^{(N)} \in [0, 1]$ of the winning color in cycle `N` (`0.0` for filtered beads).
- **`bead_confidence` (`lr_v9`):** Calibrated Stage-2 bead correctness probability $\sigma(\text{abstain\_score}) \in [0, 1]$, preserved even on filtered beads so you can inspect borderline calls.

#### Live Post-Run Tuning (Summary Tab)

After bead generation finishes, you can adjust the filter tradeoff immediately without re-running decoding:

- **Heuristic `lr_v9`:** adjusts the Stage-2 abstention threshold in steps of `0.25`. **Lower Invalid** tightens the filter; **Lower Filter** loosens it; **Reset Filter** restores the selected preset threshold.
- **StarDist + Voronoi:** adjusts the Voronoi rescue ratio (`1.00–1.50` in steps of `0.05`). **Lower Invalid** raises the ratio; **Lower Filter** lowers it; **Min Invalid** reverts to pure StarDist calls.

### Additional Tables (StarDist + Voronoi Only)

- **`beads_stardist.csv`** — Per-cycle argmax StarDist calls (`cyN`), winning probability (`cyN_confidence`), and every channel probability (`cyN_p0`, `cyN_p1`, …). Controlled by **StarDist min probability**.
- **`beads_voronoi.csv`** — Per-cycle argmax Voronoi calls (`cyN`), margin `(best - second) / (best + second)` (`cyN_margin`), winning median intensity (`cyN_intensity`), and per-channel medians (`cyN_i0`, `cyN_i1`, …). Controlled by **Voronoi min intensity**.
- **Excel export:** StarDist and Voronoi share `beads_calls.xlsx` (sheets `stardist` and `voronoi`) up to 1,048,575 rows; larger datasets fall back to CSV.

---

## Adding a New Decoder

Bead decoding is decoupled from the GUI via the `decoders/` plugin registry. Registering a `DecoderSpec` automatically populates the **Decoder** dropdown, options panel, worker dispatch, and live post-run tuning controls without modifying `view/` or `viewmodel/`.

See [docs/DECODERS.md](docs/DECODERS.md) for the full developer guide (`DecoderSpec`, `DecoderParam`, `PostFilter`, and output DataFrame contract).

---

## Troubleshooting

### Smaller beads are missing
Lower **Area Multiplier** below `1.8`. If beads are still missed, switch **Decoder** to **StarDist + Voronoi** and enable **Use StarDist for bead center detection** (slower; ignores **Area Multiplier**).

### First `lr_v9` run takes a few extra seconds
`lr_v9` uses Numba `@njit` kernels with on-disk caching (`cache=True`). The very first run compiles the kernels; subsequent runs reuse the cached machine code.

### Packaging & `uv.lock`
- Decoder weight JSONs live under `assets/decoders/` and are bundled automatically by PyInstaller (`datas = [('assets', 'assets')]`).
- GitHub Actions runs `uv sync --frozen --extra build` followed by PyInstaller. Always keep `uv.lock` updated (`uv lock`) whenever modifying dependencies in `pyproject.toml`.

---

## Repository Layout

- `main.py`, `align_arrays.py`, `image_processing.py`, `utils.py`: core application & image processing modules.
- `decoders/`: modular decoder registry (`registry.py`), contracts & `PostFilter` adapters (`base.py`), built-ins (`builtins.py`), and `lr_v9` cycle classifier (`heuristic_classifier.py`).
- `heuristic_v8.py`, `heuristic_numba.py`: Numba-accelerated physics & Exact-K 2.0 scoring kernels for `lr_v9`.
- `model/`, `view/`, `viewmodel/`: PyQt6 MVVM application layer.
- `assets/`: packaged UI assets, StarDist models, and `assets/decoders/heuristic_lr_v9.json`.
- `docs/`: architecture & developer documentation (`docs/DECODERS.md`).
- `tests/`: unit, integration, and end-to-end tests.
- `notebooks/`, `data/raw/`, `data/results/`, `tmp/`: exploratory notebooks, datasets, outputs, and local scratch files (keep root clean).
