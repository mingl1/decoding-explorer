# MIST Decoding 3.0

StarDist decoding runs when **Use StarDist for fluorescent layers** is checked. Each bead has one location. Each cycle adds one color.

## Glossary

Controls are in the side panel. **Statistics & Export** has a **Summary** tab.

| Control | Section | Default | Changes |
| --- | --- | --- | --- |
| Assign Cycles | Dataset | | Which image is which cycle |
| Apply shading correction | Align Arrays | On | Brightfield before alignment |
| Align Ch | Align Arrays | 0 | Brightfield channel |
| Max Size | Align Arrays | 10000 | Field size |
| Num Tiles | Align Arrays | 10 | Alignment tiles |
| Overlap | Align Arrays | 250 | Tile overlap, pixels |
| NCC Thresh | Align Arrays | 0.70 | When ITK registration runs |
| Auto accept if all cycles above | Align Arrays | Off, 0.70 | Skip the preview when every cycle is at least this score |
| Use StarDist for fluorescent layers | Bead Generation | On | StarDist scoring |
| Model Path | Bead Generation | model_5_400epoch | StarDist model |
| Guess Num Tiles for fluorescent layers | Bead Generation | On | StarDist tile count |
| Area Multiplier | Bead Generation | 1.8 | Smallest brightfield object kept |
| Use StarDist for bead center detection | Bead Generation | Off | StarDist bead centers. Slower. |
| StarDist min probability | Bead Generation | 0 | StarDist table |
| Voronoi min intensity | Bead Generation | 0 | Voronoi table |
| Upload Protein Key | Statistics & Export → Summary | None | Protein counts |
| Lower Invalid / Lower Filter / Min Invalid | Statistics & Export → Summary | Ratio 1.0 | Ensemble file |
| Ready / Comprehensive, CSV / XLSX | Export dialog | Ready, CSV | Ensemble columns and file type |

Fixed settings: CLAHE clip limit 2.0 and tiles about 7 pixels wide. Alignment contrast uses the 50th to 99th percentile. Beads within 10 pixels of the border are removed. Fluorescence is scaled from the 1st to the 99.8th percentile. StarDist detection probability is 0.1 when a side is 2000 pixels or less, and 0.25 above that. Non-maximum suppression is 0.1. The ensemble uses a Voronoi color only when the winning intensity is at least 0.1.

## Input

Load one image per cycle and assign it with **Assign Cycles**. Cycle 1 is the reference brightfield and `cy0`. Cycle 2 is `cy1`.

Each image has a reference channel, then the fluorescent channels. Color `0` is the first channel after the reference. Three fluorescent colors is usual. The protein key is optional and is only used for protein counts.

Fluorescence is loaded one channel at a time.

## Pipeline

1. **Shading.** **Align to Reference** runs **Apply shading correction** on the reference channel of every cycle: 16-bit to 8-bit, CLAHE, back to 16-bit. Fluorescence is left unmodified.

2. **Alignment.** Brightfields are contrast-stretched and split into tiles. Each tile is aligned with optical flow. If the match is below 0.5, feature matching is tried. If it is still below **NCC Thresh**, ITK registration is tried. The transform is applied to every channel. Accept the preview. Check **Auto accept if all cycles above** to skip the preview when every cycle's lowest tile score is at least the value next to that box. Later steps use this alignment, cropped to **Max Size**.

3. **Bead locations.** Found once, on the Cycle 1 brightfield. **Area multiplier** sets the smallest object kept. Beads within 10 pixels of the border are removed. The same locations are used for every cycle.

4. **StarDist.** Each aligned fluorescence channel is scaled to 0–1, normalized by percentile, and passed to the model. The value saved for a bead is that channel's cell probability. Voronoi uses the aligned pixel values before this normalization.

5. **Calls.** The StarDist table is written from those probabilities. The ensemble keeps a StarDist color only when every cycle has exactly one channel, and uses Voronoi for the rest.

## Output

Export writes all three tables. Choose CSV or XLSX in the dialog. **Ready** and **Comprehensive** change only the ensemble file.

`x` and `y` are pixel positions. `cyN` is the color for that cycle. `255` means no color. Rows set to 255 still include their scores.

### StarDist — `beads_stardist.csv`

For each cycle, the color is the channel with the highest cell probability. **StarDist min probability** (0 to 1) affects this table only.

| Column | Meaning |
| --- | --- |
| `cyN` | Winning channel. `255` when every probability is 0, or the winner is below the cutoff. |
| `cyN_confidence` | Winning probability. Still saved when the color is `255`. |
| `cyN_p0`, `cyN_p1`, … | Probability of each fluorescent channel. |

### Voronoi — `beads_voronoi.csv`

For each cycle, the color is the channel with the highest raw median inside the bead's Voronoi cell. This includes beads that StarDist already called. **Voronoi min intensity** affects this table only. It uses the same units as `cyN_intensity`.

| Column | Meaning |
| --- | --- |
| `cyN` | Winning channel. `255` when every intensity is 0, or the winner is below the cutoff. |
| `cyN_margin` | `(best - second) / (best + second)`. 0 when both are 0. 1 when only one channel has intensity. |
| `cyN_intensity` | Raw median of the winning channel. |
| `cyN_i0`, `cyN_i1`, … | Raw median of each fluorescent channel. |

### Ensemble — `beads_result.csv`

A bead keeps its StarDist colors only when every cycle has exactly one channel. Otherwise every cycle is `255`. Voronoi fills those beads when, in every cycle, the winning normalized intensity is at least 0.1 and the best-to-second ratio is at least the selected ratio.

The ratio goes from 1.0 to 1.5 in steps of 0.05, and applies to this file only. **Lower Invalid** raises it. **Lower Filter** lowers it. **Min Invalid** removes the Voronoi colors. The StarDist and Voronoi files stay as written.

**Ready** writes `x`, `y`, and `cyN`. **Comprehensive** also writes `cyN_confidence`.

### Excel

StarDist and Voronoi share `beads_calls.xlsx` (sheets `stardist` and `voronoi`) when each table has at most 1,048,575 data rows. Larger tables are `beads_stardist.csv` and `beads_voronoi.csv`. The ensemble file is its own `beads_result.xlsx` or `beads_result.csv`.

## Troubleshooting

### Smaller beads are missing

Lower **Area multiplier** below 1.8.

If beads are still missing, turn on **Use StarDist for bead center detection**. StarDist then finds the bead centers on the Cycle 1 brightfield, and also scores every fluorescent channel, so this takes longer. **Area multiplier** is ignored. Beads within 10 pixels of the border are still removed.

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
