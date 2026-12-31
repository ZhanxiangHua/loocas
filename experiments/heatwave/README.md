# Heatwaves of 2020 to 2022

**Question:** how many ensemble members see a heatwave coming, compared with IFS-ENS?

**Events:** all 17 heatwaves of 2020 to 2022 in ExtremeWeatherBench (1, 4 and 12 per year). None was left out. The temperature is the mean 2 m temperature over land in the box of the event, at its peak in ERA5.

**Result**, mean over the events, for forecasts from 1 to 5 days before the peak:

| | Loocas | IFS-ENS | 90% range of the difference excludes zero |
|:--|--:|--:|:--|
| members at least as warm as ERA5 | 20 to 29% | 10 to 15% | only on day 5 |
| members at most 1 °C colder than ERA5, or warmer | 59 to 89% | 34 to 67% | up to day 6 |
| error of the ensemble mean | -0.3 to -1.0 °C | -0.8 to -1.5 °C | up to day 5 |
| CRPS of the regional temperature | 0.29 to 0.74 °C | 0.67 to 1.18 °C | up to day 5 |

Loocas is ahead for 11 events. IFS-ENS is ahead for both events in Australia, France and Texas. The two are level for the UK in July 2022 and for East Antarctica, which both miss. After a week, neither ensemble has a lead. ERA5 is the truth and the starting state of Loocas, which favors it.

`forecast --members 0` with the deterministic checkpoint gives the deterministic forecasts of the project page. The commands, events, boxes and the rule for the peak are at the top of `run.py`. The forecasts need a GPU and ERA5 for 2020 to 2022 (13.2 GB per year). For our results, the starting states of 2022 came from NCAR's copy of ERA5, averaged to our grid in the same way; on two dates of 2021, they agreed with the WeatherBench 2 files to 0.003% of a standard deviation.
