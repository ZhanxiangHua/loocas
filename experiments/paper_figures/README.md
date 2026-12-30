# Figures and tables of the paper

`make_figures.py` draws all figures and writes the rows of two tables from result files. It skips what has no results yet.

```bash
uv run --with matplotlib python experiments/paper_figures/make_figures.py --out figures                  # all, default folders
uv run --with matplotlib python experiments/paper_figures/make_figures.py scorecard ssr --out figures    # these two need only the reference scores
```

| Output | Results it needs | Made by |
|:--|:--|:--|
| `frontier.pdf`, `speed_rows.tex` | `--timing-dir`, `--skill-dir`, `--ref-dir` | [`other_eval/`](../other_eval), `loocas download reference` |
| `scorecard.pdf`, `ssr.pdf` | `--ref-dir`; our own scores are in `scores/` | `loocas download reference` |
| `loop.pdf`, `loop_rows.tex` | `--loop-dir` | [`loop_ablation/run_all.sh`](../loop_ablation) |
| `passes.pdf` (first version of Loocas) | `base_full` and `after_k4` in `--loop-dir` | `loop_ablation/evaluate.py`, see its README |
| `heatwave.pdf` | `--heatwave-dir` | [`heatwave/`](../heatwave) |
| `cyclones.pdf`, `cyclone_rows.tex` | `--cyclone-dir` | [`cyclones/`](../cyclones) |
| `design.pdf` | one forecast by the ensemble model | `design_data.py`, then `make_design.py` |

```bash
python experiments/paper_figures/design_data.py checkpoints/loocas-ensemble.safetensors data/era5 runs/figures/design_data.npz    # GPU, ERA5 of 2021
uv run --with matplotlib python experiments/paper_figures/make_design.py runs/figures/design_data.npz figures/design.pdf
```

Two scripts print the numbers that the text quotes, both on a CPU: `model_numbers.py CHECKPOINT` the parameters by part, how much every pass changes the
shared weights and how far the noise fields reach, and `text_numbers.py` the scores.

`appendix.py` draws the figures and tables of the appendix. It needs the same files and the folder `--more-dir`:

| File in `--more-dir` | Used for | Made by |
|:--|:--|:--|
| `spectra/loocas_*.npz`, `native_*.npz`, `ranks_loocas.npz` | spectra, table of all 69 variables, rank histograms | `appendix_data.py run`, once per checkpoint (GPU) |
| `spectra/u_cast.npz`, `spectra/stormer.npz` | spectra | `appendix_data.py convert`, from the files of `other_eval/skill.py` |
| `wb2_spectra/*.json` | spectra of FuXi, Pangu-Weather, GraphCast, IFS | `appendix_data.py wb2` |
| `maps_data.npz` | global maps | `maps_data.py` (GPU) |

```bash
python experiments/paper_figures/maps_data.py checkpoints data/era5 runs/appendix/maps_data.npz
uv run --with matplotlib python experiments/paper_figures/appendix.py --out figures --more-dir runs/appendix
```

The maps need the coastlines of Natural Earth (`ne_50m_coastline.shp`) where cartopy keeps them; the error message says where to get them.
The table of the noise ablation is printed by [`noise_ablation/evaluate.py`](../noise_ablation).
