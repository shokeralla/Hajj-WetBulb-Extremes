# Hajj humid-heat risk: code

Code for *When the Hajj returns to summer: station-based wet-bulb extremes, reanalysis underestimation and humid-heat risk under a moving calendar window in western Saudi Arabia* (A. A. Shokeralla, submitted to Bulletin of Atmospheric Science and Technology).

## Requirements

Python 3.10 or later.

```
pip install -r requirements.txt
```

The ERA5 step needs a free Copernicus Climate Data Store account:

1. Register at https://cds.climate.copernicus.eu and accept the licence of the dataset
   "ERA5 hourly time-series data on single levels from 1940 to present".
2. Put your API key in `~/.cdsapirc` (Windows: `C:\Users\<you>\.cdsapirc`):

```
url: https://cds.climate.copernicus.eu/api
key: <your-key>
```

## Run order

All scripts are run from the same folder; data go to `./data`, results to `./results`.

| Step | Command | What it does | Time |
| --- | --- | --- | --- |
| 1 | `python 01_download_and_wetbulb.py --list` | Lists the three nearest Saudi GHCNh stations per city | seconds |
| 1 | `python 01_download_and_wetbulb.py --ids Makkah_OEMK=SAI0000OEMK` | Downloads GHCNh hourly files, applies GHCNh/ISD quality codes, computes hourly Tw (psychrometric), daily maxima and the Umm al-Qura Hajj calendar | ~10 min |
| 2 | `python 02_qc_extremes.py` | Spike, climatology, buddy and fault-episode checks; supported daily maxima | ~1 min |
| 3 | `python 04_homogeneity_era5.py --era5` | Downloads ERA5 time series; composite and ERA5-referenced homogeneity (single and multiple breaks); station vs ERA5 tail comparison | ~5 min |
| 4 | `python 03_evt_models.py` | Annual and moving-window GEV with GMST covariate, block bootstrap, Hajj-window risk, PIT validation (Jeddah corrected, earliest segment taken as correct) | 6–8 min |
| 4 | `python 03_evt_models.py --adjust last` | Same, latest segment taken as correct | 6–8 min |
| 4 | `python 03_evt_models.py --source era5` | Same model fitted to ERA5 | 6–8 min |
| 5 | `python 05_compare_station_era5.py` | Figure 1 and Table 6 (station vs ERA5) | seconds |

Note the order: step 3 (`04_...`) must run before step 4 (`03_...`), because the modelling script reads the detected breaks from `results/breaks_era5.csv`.

Useful options of `03_evt_models.py`: `--boot 1000` (more bootstrap replicates), `--covariate year` (linear time trend instead of GMST), `--cities Jeddah Makkah`, `--adjust none|first|last|truncate`.

## Station selection in the paper

Jeddah `SAI0000OEJN`, Makkah `SAI0000OEMK` (added with `--ids Makkah_OEMK=SAI0000OEMK`; the default nearest station, Mina, is stored under the label Makkah), Yanbu `SAU040439-1`, Jizan `SAM00041141`, Taif `SAI0000OETF`, Al-Baha `SAI0000OEBA`. Mina `SAM00041031` is used for qualitative checks only.

In `02_qc_extremes.py` the label `Makkah` refers to the OEMK file (`hourly_Makkah_OEMK.parquet`) and `Mina` to the default Makkah file.

## Data sources

- GHCNh hourly, NOAA NCEI: https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly
- ERA5 hourly time series on single levels, Copernicus Climate Data Store (CC-BY 4.0)
- GISTEMP v4, NASA GISS: https://data.giss.nasa.gov/gistemp/

## Licence

MIT. Please cite the paper when using the code.
