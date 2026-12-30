# Heatwaves of 2020 and 2021

**Question:** how early does Loocas see a heatwave, compared with IFS-ENS?

**Result, Pacific Northwest, June 2021** (mean 2 m temperature over land in the box, 30.5 °C in ERA5): both ensembles miss it by about 7 °C ten days ahead.
Six days ahead, the mean of Loocas is 0.7 °C too cold and that of IFS-ENS 1.9 °C; five days ahead, both are 1.7 to 1.8 °C too cold. In the hottest grid cell IFS-ENS is closer. ERA5 as truth favours Loocas.

`forecast --members 0` with the deterministic checkpoint gives the deterministic forecasts of the project page. The commands, events, boxes and the rule for the peak are at the top of `run.py`. The forecasts need a GPU and ERA5 for 2020 and 2021.
