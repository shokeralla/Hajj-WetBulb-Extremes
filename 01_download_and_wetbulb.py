"""
Step 1 - Hajj humid-heat project
Download GHCNh hourly records for six western-Saudi stations, compute wet-bulb
temperature (Tw), and build the daily / annual / Hajj-window series used in the
extreme-value analysis.

Run locally:
    pip install pandas numpy requests pyarrow hijridate
    python 01_download_and_wetbulb.py            # lists candidate stations, then processes
    python 01_download_and_wetbulb.py --list     # only list candidate stations

Outputs (folder ./data):
    stations_selected.csv     chosen GHCNh station per city
    raw/GHCNh_<ID>_por.psv     raw period-of-record files (cached)
    hourly_<city>.parquet      cleaned hourly T, Td, p, Tw
    daily_<city>.csv           daily max Tw (+ completeness flags)
    annual_max.csv             annual maxima of daily-max Tw, all cities
    hajj_windows.csv           Gregorian dates of 8-13 Dhu al-Hijjah, 1970-2060
    hajj_window_max.csv        max Tw inside each year's Hajj window, all cities
"""

import argparse
import io
import os
import sys

import numpy as np
import pandas as pd

BASE = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly"
STATION_LIST_URL = f"{BASE}/doc/ghcnh-station-list.csv"
POR_URL = BASE + "/access/by-station/GHCNh_{sid}_por.psv"

OUT = "data"
RAW = os.path.join(OUT, "raw")

# Target locations (approximate airport / city coordinates)
TARGETS = {
    "Jeddah":  (21.68, 39.16),
    "Makkah":  (21.43, 39.83),
    "Taif":    (21.48, 40.54),
    "AlBaha":  (20.30, 41.64),
    "Jizan":   (16.90, 42.58),
    "Yanbu":   (24.14, 38.06),
}

START_YEAR = 1979          # ERA5 era; change if you want a longer record
MIN_OBS_PER_DAY = 8        # a day counts only with >= 8 hourly/synoptic reports
MIN_DAYS_PER_YEAR = 300    # a year counts only with >= 300 valid days


# ---------------------------------------------------------------- thermodynamics
def es_hpa(t_c):
    """Saturation vapour pressure over water (Bolton 1980), hPa."""
    return 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))


def wetbulb_psychrometric(t_c, td_c, p_hpa, n_iter=50):
    """
    Isobaric (psychrometric) wet-bulb temperature, solved by vectorised bisection:
        es(Tw) - A(Tw) * p * (T - Tw) = e,   A = 6.53e-4 * (1 + 0.000944 Tw)  (WMO, aspirated)
    Tw always lies between Td and T, so bisection is guaranteed to converge.
    """
    t = np.asarray(t_c, float)
    td = np.minimum(np.asarray(td_c, float), t)
    p = np.asarray(p_hpa, float)
    e = es_hpa(td)
    lo, hi = td.copy(), t.copy()
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        a = 6.53e-4 * (1.0 + 0.000944 * mid)
        f = es_hpa(mid) - a * p * (t - mid) - e
        hi = np.where(f > 0, mid, hi)
        lo = np.where(f > 0, lo, mid)
    return 0.5 * (lo + hi)


def wetbulb_stull(t_c, rh_pct):
    """Stull (2011) empirical formula - used only as a cross-check (valid at ~1013 hPa)."""
    t, rh = np.asarray(t_c, float), np.asarray(rh_pct, float)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
            + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def pressure_from_elevation(z_m):
    """Standard-atmosphere station pressure (hPa) - fallback when pressure is missing."""
    return 1013.25 * (1 - 2.25577e-5 * np.asarray(z_m, float)) ** 5.25588


# ---------------------------------------------------------------- station metadata
def load_station_list():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "ghcnh-station-list.csv")
    if not os.path.exists(path):
        _download(STATION_LIST_URL, path)
    st = pd.read_csv(path, header=None, dtype=str, on_bad_lines="skip")
    st = st.iloc[:, :6]
    st.columns = ["id", "lat", "lon", "elev", "state", "name"]
    for c in ["lat", "lon", "elev"]:
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st["name"] = st["name"].str.strip()
    return st.dropna(subset=["lat", "lon"])


def nearest_saudi(st, lat, lon, k=3):
    sa = st[st["id"].str.startswith("SA")].copy()   # FIPS country code for Saudi Arabia
    r = np.radians
    d = 6371 * np.arccos(np.clip(
        np.sin(r(lat)) * np.sin(r(sa["lat"])) +
        np.cos(r(lat)) * np.cos(r(sa["lat"])) * np.cos(r(sa["lon"] - lon)), -1, 1))
    sa["dist_km"] = d.round(1)
    return sa.nsmallest(k, "dist_km")


# ---------------------------------------------------------------- download / read
def _download(url, path):
    import requests
    print(f"  downloading {url}")
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)


WANTED = ["date", "year", "month", "day", "hour", "minute", "elevation",
          "temperature", "temperature_quality_code",
          "dew_point_temperature", "dew_point_temperature_quality_code",
          "station_level_pressure", "station_level_pressure_quality_code"]


def read_por(sid):
    """Read a GHCNh .psv file; column names are matched case-insensitively."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"GHCNh_{sid}_por.psv")
    if not os.path.exists(path):
        _download(POR_URL.format(sid=sid), path)
    with open(path, encoding="utf-8", errors="replace") as f:
        header = [c.strip() for c in f.readline().rstrip("\n").split("|")]
    lookup = {c.lower(): c for c in header}
    use = [lookup[w] for w in WANTED if w in lookup]
    if "temperature" not in lookup or "dew_point_temperature" not in lookup:
        raise KeyError(f"temperature/dew point columns not found. Header is:\n{header}")
    df = pd.read_csv(path, sep="|", usecols=use, dtype=str, low_memory=False)
    df.columns = [c.lower() for c in df.columns]
    return df


def _timestamps(df):
    if {"year", "month", "day", "hour"} <= set(df.columns):
        num = {k: pd.to_numeric(df[k], errors="coerce") for k in ["year", "month", "day", "hour"]}
        num["minute"] = pd.to_numeric(df.get("minute", 0), errors="coerce")
        parts = pd.DataFrame(num).fillna({"minute": 0})
        return pd.to_datetime(parts, errors="coerce")
    return pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_localize(None)


def clean_hourly(df, elev_meta=np.nan):
    """Keep reports that passed GHCNh QC (blank quality code), build UTC timestamps."""
    # Legacy ISD codes 0,1,4,5,9,A... mean "passed / not checked"; only codes that flag
    # suspect or erroneous values are removed:
    #   ISD: 2,3,6,7     GHCNh QC failures: L o F U D d W K C T S h V w N E p H
    BAD = {"2", "3", "6", "7", "L", "o", "F", "U", "D", "d", "W", "K", "C",
           "T", "S", "h", "V", "w", "N", "E", "p", "H"}

    def ok(col):
        q = df.get(f"{col}_quality_code")
        if q is None:
            return pd.Series(True, index=df.index)
        return ~q.astype(str).str.strip().isin(BAD)

    qcol = df.get("temperature_quality_code")
    if qcol is not None:
        codes = qcol.fillna("<blank>").astype(str).str.strip().replace("", "<blank>")
        print("  temperature QC codes:", codes.value_counts().head(8).to_dict())

    out = pd.DataFrame({
        "time_utc": _timestamps(df),
        "T":  pd.to_numeric(df["temperature"], errors="coerce").where(ok("temperature")),
        "Td": pd.to_numeric(df["dew_point_temperature"], errors="coerce").where(ok("dew_point_temperature")),
        "p":  (pd.to_numeric(df["station_level_pressure"], errors="coerce").where(ok("station_level_pressure"))
               if "station_level_pressure" in df.columns else np.nan),
    })
    elev = (pd.to_numeric(df["elevation"], errors="coerce").median()
            if "elevation" in df.columns else np.nan)
    if not np.isfinite(elev):
        elev = elev_meta
    ts = out["time_utc"].dropna()
    if len(ts):
        print(f"  raw file: {len(df):,} rows, {ts.min():%Y}-{ts.max():%Y}")
    out = out.dropna(subset=["time_utc", "T", "Td"])
    out = out[(out["T"].between(-10, 55)) & (out["Td"].between(-40, 35)) & (out["Td"] <= out["T"] + 0.5)]
    p_std = float(pressure_from_elevation(elev if np.isfinite(elev) else 0))
    out["p_filled"] = out["p"].where(out["p"].between(500, 1100)).fillna(p_std)
    out = out[out["time_utc"].dt.year >= START_YEAR]
    # one report per hour: keep the one closest to the top of the hour
    out["hour"] = out["time_utc"].dt.floor("h")
    out = out.sort_values("time_utc").groupby("hour", as_index=False).first()
    out["Tw"] = wetbulb_psychrometric(out["T"], out["Td"], out["p_filled"])
    rh = 100 * es_hpa(out["Td"]) / es_hpa(out["T"])
    out["Tw_stull"] = wetbulb_stull(out["T"], rh)
    out["time_local"] = out["hour"] + pd.Timedelta(hours=3)        # Arabia Standard Time
    return out[["hour", "time_local", "T", "Td", "p", "p_filled", "Tw", "Tw_stull"]], elev


def daily_series(h):
    h = h.copy()
    h["date"] = h["time_local"].dt.normalize()
    g = h.groupby("date")
    d = pd.DataFrame({
        "Tw_max": g["Tw"].max(),
        "T_max": g["T"].max(),
        "n_obs": g["Tw"].size(),
        "has_afternoon": g["time_local"].apply(lambda s: s.dt.hour.between(12, 17).any()),
    })
    d["valid"] = (d["n_obs"] >= MIN_OBS_PER_DAY) & d["has_afternoon"]
    return d


# ---------------------------------------------------------------- Hajj calendar
def hajj_windows(y0=1970, y1=2060):
    """Gregorian dates of 8-13 Dhu al-Hijjah (Umm al-Qura calendar)."""
    try:
        from hijridate import Gregorian, Hijri
    except ImportError:
        from hijri_converter import Gregorian, Hijri
    rows = []
    h_start = Gregorian(y0, 1, 1).to_hijri().year
    h_end = Gregorian(y1, 12, 31).to_hijri().year
    for hy in range(h_start, h_end + 1):
        try:
            a = Hijri(hy, 12, 8).to_gregorian()
            b = Hijri(hy, 12, 13).to_gregorian()
        except (ValueError, OverflowError):
            continue
        rows.append({"hijri_year": hy, "start": pd.Timestamp(a.year, a.month, a.day),
                     "end": pd.Timestamp(b.year, b.month, b.day)})
    w = pd.DataFrame(rows)
    w["greg_year"] = w["start"].dt.year
    w["start_doy"] = w["start"].dt.dayofyear
    return w


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="only list candidate stations")
    ap.add_argument("--ids", nargs="*", help="override: City=GHCNh_ID pairs, e.g. Jeddah=SAM00041024")
    args = ap.parse_args()

    st = load_station_list()
    chosen = {}
    print("\nCandidate Saudi GHCNh stations (3 nearest per city):")
    for city, (lat, lon) in TARGETS.items():
        near = nearest_saudi(st, lat, lon)
        print(f"\n{city}:")
        print(near[["id", "name", "lat", "lon", "elev", "dist_km"]].to_string(index=False))
        chosen[city] = near.iloc[0]["id"]
    if args.ids:
        for pair in args.ids:
            city, sid = pair.split("=")
            chosen[city] = sid
    if args.list:
        return

    sel = pd.DataFrame([{"city": c, "id": s} for c, s in chosen.items()])
    sel.to_csv(os.path.join(OUT, "stations_selected.csv"), index=False)

    win = hajj_windows()
    win.to_csv(os.path.join(OUT, "hajj_windows.csv"), index=False)

    annual, hajj = [], []
    for city, sid in chosen.items():
        print(f"\n=== {city} ({sid}) ===")
        try:
            raw = read_por(sid)
        except Exception as exc:                       # keep going if one station fails
            print(f"  FAILED: {exc}")
            continue
        meta = st.loc[st["id"] == sid, "elev"]
        h, elev = clean_hourly(raw, float(meta.iloc[0]) if len(meta) else np.nan)
        if h.empty:
            print("  no usable T/Td reports - skipped")
            continue
        h.to_parquet(os.path.join(OUT, f"hourly_{city}.parquet"), index=False)
        d = daily_series(h)
        d.to_csv(os.path.join(OUT, f"daily_{city}.csv"))
        pfill = h["p"].isna().mean()
        print(f"  elevation {elev:.0f} m | hourly rows {len(h):,} | "
              f"{h['hour'].min():%Y}-{h['hour'].max():%Y} | pressure filled {pfill:.0%}")
        print(f"  Tw psychrometric vs Stull: mean diff {np.nanmean(h['Tw'] - h['Tw_stull']):+.2f} C")

        dv = d[d["valid"]]
        yrs = dv.groupby(dv.index.year)
        ann = pd.DataFrame({"Tw_annmax": yrs["Tw_max"].max(), "n_valid_days": yrs.size()})
        ann = ann[ann["n_valid_days"] >= MIN_DAYS_PER_YEAR]
        ann["city"] = city
        annual.append(ann.rename_axis("year").reset_index())
        print(f"  usable years: {len(ann)} | max Tw on record {dv['Tw_max'].max():.1f} C")

        for _, w in win.iterrows():
            seg = d.loc[w["start"]:w["end"]]
            if len(seg) and seg["valid"].all():
                hajj.append({"city": city, "greg_year": w["greg_year"], "start": w["start"].date(),
                             "start_doy": w["start_doy"], "Tw_max_hajj": seg["Tw_max"].max()})

    if annual:
        pd.concat(annual).to_csv(os.path.join(OUT, "annual_max.csv"), index=False)
    if hajj:
        pd.DataFrame(hajj).to_csv(os.path.join(OUT, "hajj_window_max.csv"), index=False)
    print("\nDone. Files are in ./data")


if __name__ == "__main__":
    sys.exit(main())
