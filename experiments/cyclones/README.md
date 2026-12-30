# Tracks of Atlantic hurricanes in 2020

**Question:** how well does Loocas predict where a hurricane goes, compared with IFS-ENS?

**Result:** mean error of the members in km, lower is better.

| Test | Model | 24 h | 48 h | 72 h | 96 h | 120 h |
|:--|:--|--:|--:|--:|--:|--:|
| One start per storm, about 48 h before peak wind | Loocas | 63 | 124 | 226 | 245 | 359 |
| | IFS-ENS | 75 | 156 | 330 | 348 | 430 |
| | storms | 12 | 12 | 10 | 4 | 4 |
| All 00 UTC starts | Loocas | 75 | 123 | 216 | 392 | 716 |
| | IFS-ENS | 90 | 179 | 280 | 458 | 783 |
| | storms (starts) | 13 (75) | 13 (62) | 10 (47) | 10 (35) | 7 (23) |

Loocas is clearly better on days 1 to 3. On day 4 its mean error is 14% smaller, only just outside the range of chance, and on day 5 the difference is within it. The limits of ExtremeWeatherBench for the tracker give the same picture.

All 14 Atlantic hurricanes of 2020, 50 members of each model, the same tracker for both, errors against the IBTrACS best tracks. The rules for
storms, starts and the tracker are at the top of `run.py`. They were fixed before the first forecast of 2020 was made; the limits of the
tracker were set on ERA5 of 2019.

```bash
curl -O https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv   # 55 MB
python experiments/cyclones/run.py observe --out runs/cyclones --best-tracks ibtracs.NA.list.v04r01.csv     # reads IFS-ENS and ERA5 online
python experiments/cyclones/run.py check --out runs/cyclones                                                # optional: the tracker on ERA5 of 2019
python experiments/cyclones/run.py forecast --out runs/cyclones --data-dir data/era5 --checkpoint checkpoints/loocas-ensemble.safetensors    # GPU, ERA5 of 2020
python experiments/cyclones/run.py score --out runs/cyclones
```

**Limits:** Marco and Nana are missing from the first test, because almost no Loocas member has a closed low for them. ERA5 at 00 UTC contains observations up to
09 UTC, which IFS-ENS did not have. The grid spacing is 1.5°, so the central pressure and wind of a hurricane are far too weak. Only the track is scored, not the intensity.
