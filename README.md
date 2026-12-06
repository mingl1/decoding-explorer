# MIST Decoding 3.0

StarDist decoding, on when **Use StarDist for fluorescent layers** is checked. One bead location, one color per cycle.

## Glossary

Side panel. **Statistics & Export** has a **Summary** tab.

| Control | Section | Default | Changes |
| --- | --- | --- | --- |
| Assign Cycles | Dataset | | Which image is which cycle |
| Apply shading correction | Align Arrays | On | Brightfield before alignment |
| Align Ch | Align Arrays | 0 | Brightfield channel |
| Max Size | Align Arrays | 10000 | Field size |
| Num Tiles | Align Arrays | 10 | Alignment tiles |
| Overlap | Align Arrays | 250 | Tile overlap, pixels |
| NCC Thresh | Align Arrays | 0.70 | ITK refinement cutoff |
| Use StarDist for fluorescent layers | Bead Generation | On | This path |
| Model Path | Bead Generation | model_5_400epoch | StarDist model |
| Guess Num Tiles for fluorescent layers | Bead Generation | On | StarDist tile count |
| Area Multiplier | Bead Generation | 1.8 | Minimum brightfield object size |
| Use StarDist for bead center detection | Bead Generation | Off | Bead finder; slower |
| StarDist min probability | Bead Generation | 0 | StarDist table |
| Voronoi min intensity | Bead Generation | 0 | Voronoi table |
| Upload Protein Key | Statistics & Export → Summary | None | Protein counts |
| Lower Invalid / Lower Filter / Min Invalid | Statistics & Export → Summary | Ratio 1.0 | Ensemble file |
| Ready / Comprehensive, CSV / XLSX | Export dialog | Ready, CSV | Ensemble columns and file type |

Fixed, not in the panel: CLAHE clip 2.0 and ~7 px tiles; alignment contrast p50–p99; 10 px border drop; fluorescence norm p1–p99.8; StarDist probability 0.1 at or below 2000 px, 0.25 above, NMS 0.1; ensemble intensity gate 0.1.

## Input

One image per cycle, assigned with **Assign Cycles**. Cycle 1 is the reference brightfield and `cy0`. Cycle 2 is `cy1`.

Each image is a reference channel, then fluorescent channels. Color `0` is the first channel after the reference. Three fluorescent colors is typical. The protein key is optional and only feeds protein counts.

Each fluorescence plane is read on its own.

## Pipeline

1. **Shading.** **Align to Reference** runs **Apply shading correction** on every cycle's reference channel: 16-bit to 8-bit, CLAHE, back to 16-bit. Fluorescence is left as captured.

2. **Alignment.** Brightfields are contrast-stretched and split into tiles. Each tile is matched by optical flow, then feature matching if NCC is below 0.5, then ITK if it is still below **NCC Thresh**. That transform is applied to every channel. Accept the preview. Later steps read through the warp, cropped to **Max Size**.

3. **Bead locations.** Once, from the Cycle 1 brightfield. **Area multiplier** sets the minimum object size. Beads within 10 px of the border are dropped. The same locations are used for every cycle.

4. **StarDist.** Each aligned fluorescence channel is scaled to 0–1, percentile-normalized, and run through the model. The score at a bead is that channel's cell probability. Voronoi uses the raw aligned pixels, before this normalization.

5. **Calls.** StarDist colors are saved before cleanup. The ensemble keeps a StarDist color only when every cycle has exactly one channel, and fills the rest from Voronoi.

## Output

Export writes all three tables. CSV or XLSX is chosen in the dialog. **Ready** and **Comprehensive** change only the ensemble file.

`x` and `y` are pixels in the processed image. `cyN` is the color. `255` is no call. Blanked rows still keep their scores.

### StarDist — `beads_stardist.csv`

Argmax cell probability per cycle. **StarDist min probability** (0–1) blanks this table only.

| Column | Meaning |
| --- | --- |
| `cyN` | Winning channel. `255` when every probability is 0, or the winner is below the cutoff. |
| `cyN_confidence` | Winning probability, kept when the color is `255`. |
| `cyN_p0`, `cyN_p1`, … | Probability of each fluorescent channel. |

### Voronoi — `beads_voronoi.csv`

Argmax raw median inside the Voronoi cell, including beads StarDist already called. **Voronoi min intensity** blanks this table only. Same units as `cyN_intensity`.

| Column | Meaning |
| --- | --- |
| `cyN` | Winning channel. `255` when every intensity is 0, or the winner is below the cutoff. |
| `cyN_margin` | `(best - second) / (best + second)`. 0 when both are 0, 1 when only one channel has intensity. |
| `cyN_intensity` | Raw median of the winning channel. |
| `cyN_i0`, `cyN_i1`, … | Raw median of each fluorescent channel. |

### Ensemble — `beads_result.csv`

A StarDist row is kept only when every cycle has exactly one channel. Otherwise the row is `255` in every cycle. Voronoi fills those rows when, in every cycle, the winning min-max intensity is at least 0.1 and best/second is at least the ensemble ratio.

The ratio runs from 1.0 to 1.5 in steps of 0.05, for this file only. **Lower Invalid** raises it, **Lower Filter** lowers it, **Min Invalid** clears the fill. The StarDist and Voronoi files are unchanged.

**Ready** writes `x`, `y`, and `cyN`. **Comprehensive** also writes `cyN_confidence`.

### Excel

StarDist and Voronoi share `beads_calls.xlsx` (sheets `stardist` and `voronoi`) when each table has at most 1,048,575 data rows. Larger tables are `beads_stardist.csv` and `beads_voronoi.csv`. The ensemble file is always its own `beads_result.xlsx` or `beads_result.csv`.

## Troubleshooting

### Smaller beads are missing

Lower **Area multiplier** below 1.8.

If they are still missing, turn on **Use StarDist for bead center detection**. StarDist then finds locations on the Cycle 1 brightfield as well as scoring every fluorescent channel, so generation takes longer. **Area multiplier** is unused while this is on. The 10 px border drop still applies.

## Root Layout

- `main.py`, `align_arrays.py`, `image_processing.py`, `utils.py`: core runtime modules.
- `model/`, `view/`, `viewmodel/`: MVVM application code.
- `tests/`: automated tests.
- `assets/`: UI and packaged application assets.
- `notebooks/`: exploratory and workflow notebooks.
- `data/raw/`: input/reference datasets.
- `data/results/`: generated outputs and result tables.
- `tmp/`: local scratch/debug/cache artifacts.

## Keep Root Clean

- Put new notebooks in `notebooks/`.
- Put newly produced CSV/TIF outputs in `data/results/`.
- Put ad-hoc debug files in `tmp/`.
