# MIST Decoding 3.0

This is the StarDist bead-decoding path. It is the path used when **Use StarDist for fluorescent layers** is checked, which is the default. Each bead keeps one location across cycles. Each cycle contributes one fluorescent color, so a 16-cycle run is a 16-color code.

## Glossary

Controls are in the side panel. **Statistics & Export** contains a **Summary** tab.

| Control | Section | Default | Changes |
| --- | --- | --- | --- |
| Assign Cycles | Dataset | | Which image is which cycle |
| Apply shading correction | Align Arrays | On | Brightfield before alignment |
| Align Ch | Align Arrays | 0 | Brightfield channel |
| Max Size | Align Arrays | 10000 | Field used for alignment and decoding |
| Num Tiles | Align Arrays | 10 | Alignment tiles |
| Overlap | Align Arrays | 250 | Alignment tile overlap, in pixels |
| NCC Thresh | Align Arrays | 0.70 | When alignment tries an ITK refinement |
| Use StarDist for fluorescent layers | Bead Generation | On | This decoding path |
| Model Path | Bead Generation | model_5_400epoch | StarDist model |
| Guess Num Tiles for fluorescent layers | Bead Generation | On | StarDist tile count |
| Area Multiplier | Bead Generation | 1.8 | How large a brightfield object must be |
| Use StarDist for bead center detection | Bead Generation | Off | Slower bead finder for missed small beads |
| StarDist min probability | Bead Generation | 0 | StarDist table only |
| Voronoi min intensity | Bead Generation | 0 | Voronoi table only |
| Upload Protein Key | Statistics & Export → Summary | None | Protein counts only |
| Lower Invalid / Lower Filter / Min Invalid | Statistics & Export → Summary | Ratio 1.0 | Ensemble file only |
| Ready / Comprehensive, CSV / XLSX | Export dialog | Ready, CSV | Ensemble columns and file type |

These are fixed: CLAHE clip limit 2.0 and about 7-pixel tiles, alignment contrast from the 50th to the 99th percentile, the 10-pixel border drop, fluorescence normalization from the 1st to the 99.8th percentile, StarDist detection probability 0.1 or 0.25, non-maximum suppression 0.1, and the ensemble intensity gate of 0.1.

## Input

Load one image per cycle and assign it in **Assign Cycles**. Cycle 1 is the reference. It supplies the brightfield used to find beads, and its fluorescence becomes `cy0` in the tables. Cycle 2 becomes `cy1`, and so on. A 16-cycle dataset is 16 assigned images.

Each image has the same layout: a reference channel, then the fluorescent channels. Color `0` is the first channel after the reference channel, color `1` is the next, and so on. Three fluorescent colors is the usual case. The protein key is optional. It is used for protein counts, and decoding runs without it.

Each fluorescence channel is read on its own, which keeps a 16- or 20-cycle run within memory.

Decoding uses the images after shading correction and alignment. Bead locations come from the reference brightfield, and each later cycle is warped onto that reference before its fluorescence is scored.

## Pipeline

1. **Correct shading on the brightfield.** **Apply shading correction** is on by default and runs when you press **Align to Reference**. It corrects the reference channel of every assigned cycle, including Cycle 1. The brightfield is scaled from 16-bit to 8-bit, CLAHE evens out the local contrast (clip limit 2.0, tiles about 7 pixels on a side), and the result is stored as a 16-bit working image. Fluorescent channels are left unchanged. Uncheck the box to align the original brightfield.

2. **Align every later cycle to Cycle 1.** The brightfields used for matching are contrast-stretched between the 50th and 99th percentiles. The field is split into tiles (**Num Tiles**, default 10, with **Overlap**, default 250 pixels). Each tile is registered to the reference by optical flow. Feature matching is tried when the normalized cross-correlation is below 0.5, and an ITK refinement is tried when it is still below **NCC Thresh** (default 0.70). The transform chosen for a tile is applied to every channel of that cycle, so the fluorescent images move with the brightfield. Accept the alignment preview to keep the result. Later steps read each plane through this transform, cropped to **Max Size** (default 10000 pixels).

3. **Find bead locations once.** Locations come from the Cycle 1 brightfield. **Area multiplier** (default 1.8) changes how large a brightfield object must be to count as a bead. Beads within 10 pixels of the image border are dropped. The same locations are used for every cycle.

4. **Score every fluorescent channel with StarDist.** Each aligned channel is scaled to 0–1 and percentile-normalized from the 1st to the 99.8th percentile, then passed through the StarDist model (`model_5_400epoch` unless another model path is set). The detection probability threshold is 0.1 when the image side is 2000 pixels or less, and 0.25 above that. Non-maximum suppression is 0.1. Those detection settings are fixed. At each bead, the result is a cell probability for that channel. Voronoi intensities are the raw aligned pixel values, before this normalization.

5. **Build the three call tables** described below. The StarDist table is saved from those probabilities before any later cleanup. The ensemble table is a separate decision: it keeps a StarDist color only when every cycle has exactly one channel, and it lets Voronoi fill a bead only when StarDist left that bead unassigned.

## Output

Export writes all three tables together. Choose CSV or XLSX in the export dialog. **Ready** and **Comprehensive** change only the ensemble file.

`x` and `y` are pixel coordinates in the processed image. `cyN` is the color for that cycle. `255` means no color was called. A blanked row still keeps its score, so later statistics can use beads that were not called.

### StarDist — `beads_stardist.csv`

One row per bead. For each cycle the color is the channel with the highest cell probability.

| Column | Meaning |
| --- | --- |
| `cyN` | Winning channel. `255` when every channel probability is 0, or when the winner is below **StarDist min probability**. |
| `cyN_confidence` | That winning probability. Kept when the color is `255`. |
| `cyN_p0`, `cyN_p1`, … | Probability of each fluorescent channel. |

**StarDist min probability** is on the bead-generation panel. It runs from 0 to 1 and defaults to 0, which keeps a color whenever any channel is above 0. It changes this table only.

### Voronoi — `beads_voronoi.csv`

One row per bead, including beads StarDist already called. For each cycle the color is the channel with the highest raw median intensity inside that bead’s Voronoi cell.

| Column | Meaning |
| --- | --- |
| `cyN` | Winning channel. `255` when every channel intensity is 0, or when the winner is below **Voronoi min intensity**. |
| `cyN_margin` | `(best - second) / (best + second)` on the raw medians. This is 0 when both are 0, and 1 when only one channel has intensity. |
| `cyN_intensity` | Raw median intensity of the winning channel. |
| `cyN_i0`, `cyN_i1`, … | Raw median intensity of each fluorescent channel. |

**Voronoi min intensity** defaults to 0 and is in the same raw intensity units as `cyN_intensity`. It changes this table only.

### Ensemble — `beads_result.csv`

This is the combined call. StarDist contributes a bead only when every cycle has exactly one fluorescent channel. Otherwise that bead is `255` in every cycle. Voronoi then supplies a color code only for those unassigned beads, and only when its own gates pass for every cycle:

- the winning min-max normalized intensity is at least 0.1 in every cycle
- the best-to-second ratio is at least the selected ensemble ratio in every cycle

The ratio runs from 1.0 to 1.5 in steps of 0.05 and applies to this file only. **Lower Invalid** raises it, **Lower Filter** lowers it, and **Min Invalid** clears the Voronoi fill. The StarDist and Voronoi files stay as they were written at generation time.

**Ready** writes `x`, `y`, and `cyN`. **Comprehensive** also writes `cyN_confidence` for the call that was kept.

### Excel

StarDist and Voronoi share `beads_calls.xlsx`, on sheets named `stardist` and `voronoi`, when every table has at most 1,048,575 data rows. Larger tables are written as `beads_stardist.csv` and `beads_voronoi.csv`. The ensemble file stays `beads_result.xlsx` or `beads_result.csv` on its own.

## Troubleshooting

### Smaller beads are missing

Lower **Area multiplier** below 1.8 so the brightfield detector keeps smaller objects.

If beads are still missing, turn on **Use StarDist for bead center detection**. StarDist then finds the locations on the Cycle 1 brightfield instead of the default detector. Generation takes longer, because StarDist runs on the brightfield as well as on every fluorescent channel. **Area multiplier** is unused while this option is on.

Beads within 10 pixels of the image border are still dropped. The locations found here are still shared across every cycle.

## Repository layout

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
