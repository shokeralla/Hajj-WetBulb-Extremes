"""
Step 4 - Homogeneity of station records, and station-vs-ERA5 comparison
Run after 03_evt_models.py, in the same folder.

    python 04_homogeneity_era5.py              # Part A only (no download)
    python 04_homogeneity_era5.py --era5       # Part A + download ERA5 + Part B

Part A - composite-reference homogeneity (no external data)
    For each coastal station, reference = mean JJAS anomaly of the OTHER coastal stations.
    Pettitt test on (station - reference). A break that appears for one station only
    against the composite points to that station.

Part B - ERA5 as an independent reference (needs a free Copernicus CDS account)
    Downloads hourly 2 m temperature, 2 m dew point and surface pressure at each station
    point from the ERA5 single-levels time-series dataset, computes Tw exactly as for the
    stations, then:
      * Pettitt on (station - ERA5) JJAS mean daily-max Tw   -> which station broke, when
      * tail comparison: TW99 and mean annual maximum, station vs ERA5 (Carniel et al. 2026
        compared TW99 only)
    One-time setup:  pip install cdsapi
      1. register at https://cds.climate.copernicus.eu
      2. accept the ERA5 licence (dataset page -> "Licence")
      3. copy your API key into  C:\\Users\\<you>\\.cdsapirc :
             url: https://cds.climate.copernicus.eu/api
             key: <your-key>

Outputs (folder ./results):
    homogeneity_composite.csv, homogeneity_era5.csv, era5_tail_comparison.csv
"""

import argparse
import glob
import io
import os
import zipfile
import importlib.util

import numpy as np
import pandas as pd

DATA, RES = "data", "results"
ERA5_DIR = os.path.join(DATA, "era5")
COASTAL = ["Jeddah", "Makkah", "Yanbu", "Jizan"]
ALL = COASTAL + ["Taif", "AlBaha"]
# station coordinates (GHCNh metadata)
COORDS = {
    "Jeddah": (21.6796, 39.1565), "Makkah": (21.4833, 39.8333), "Taif": (21.4834, 40.5443),
    "AlBaha": (20.2961, 41.6343), "Jizan": (16.9000, 42.5333), "Yanbu": (24.1300, 38.0700),
}
YEARS = (1979, 2025)


def _load_step1():
    spec = importlib.util.spec_from_file_location("s1", "01_download_and_wetbulb.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pettitt(x):
    x = np.asarray(x, float)
    n = len(x)
    U = np.array([np.sign(x[k + 1:, None] - x[None, :k + 1]).sum() for k in range(n - 1)])
    K = np.abs(U).max()
    return int(np.abs(U).argmax()) + 1, min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2)))


def jjas_station(city):
    d = pd.read_csv(os.path.join(DATA, f"daily_qc_{city}.csv"), index_col=0, parse_dates=True)
    d = d[d["valid"].astype(str).str.lower().eq("true")]
    d = d[d.index.month.isin([6, 7, 8, 9])]
    g = d.groupby(d.index.year)["Tw_max_qc"]
    s = g.mean()[g.size() >= 80]                 # at least 80 of 122 JJAS days
    return s


def segment_breaks(diff, min_len=8, alpha=0.05, min_shift=0.3):
    """Binary segmentation with the Pettitt test: breaks with p < alpha, segments >= min_len,
    |shift| >= min_shift C. Shifts are re-estimated from the final adjacent segment means."""
    diff = diff.dropna()
    found = []

    def rec(seg):
        if len(seg) < 2 * min_len:
            return
        k, p = pettitt(seg.values)
        if p >= alpha or k < min_len or len(seg) - k < min_len:
            return
        found.append({"break_year": int(seg.index[k]), "p": p,
                      "shift_C": seg.iloc[k:].mean() - seg.iloc[:k].mean()})
        rec(seg.iloc[:k])
        rec(seg.iloc[k:])
    rec(diff)
    found = sorted(found, key=lambda r: r["break_year"])
    edges = [diff.index.min()] + [r["break_year"] for r in found] + [diff.index.max() + 1]
    means = [diff[(diff.index >= a) & (diff.index < b)].mean() for a, b in zip(edges[:-1], edges[1:])]
    for i, r in enumerate(found):
        r["shift_C"] = means[i + 1] - means[i]
    return [r for r in found if abs(r["shift_C"]) >= min_shift]


def break_row(label, diff):
    diff = diff.dropna()
    k, p = pettitt(diff.values)
    return {"series": label, "n_years": len(diff), "change_year": int(diff.index[k]), "p": p,
            "shift_C": diff.iloc[k:].mean() - diff.iloc[:k].mean()}


# ------------------------------------------------------------------ Part A
def part_a():
    jj = {c: jjas_station(c) for c in ALL if os.path.exists(os.path.join(DATA, f"daily_qc_{c}.csv"))}
    anom = pd.DataFrame({c: s - s.mean() for c, s in jj.items()})
    rows = []
    for c in COASTAL:
        if c not in anom:
            continue
        others = [o for o in COASTAL if o != c and o in anom]
        ref = anom[others].mean(axis=1, skipna=True)
        n_ref = anom[others].notna().sum(axis=1)
        diff = (anom[c] - ref)[n_ref >= 2]
        rows.append(break_row(f"{c} vs mean({'+'.join(others)})", diff))
    if "Taif" in anom and "AlBaha" in anom:
        rows.append(break_row("Taif vs AlBaha", anom["Taif"] - anom["AlBaha"]))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(RES, "homogeneity_composite.csv"), index=False)
    print("\nPart A - composite-reference homogeneity (JJAS mean daily-max Tw):")
    print(out.to_string(index=False))
    return jj


# ------------------------------------------------------------------ Part B
def download_era5(city):
    os.makedirs(ERA5_DIR, exist_ok=True)
    target = os.path.join(ERA5_DIR, f"era5_{city}.csv")
    if os.path.exists(target):
        return target
    import cdsapi
    lat, lon = COORDS[city]
    raw = os.path.join(ERA5_DIR, f"era5_{city}.download")
    print(f"  requesting ERA5 time series for {city} ({lat}, {lon}) ...")
    cdsapi.Client().retrieve("reanalysis-era5-single-levels-timeseries", {
        "variable": ["2m_temperature", "2m_dewpoint_temperature", "surface_pressure"],
        "location": {"latitude": lat, "longitude": lon},
        "date": [f"{YEARS[0]}-01-01/{YEARS[1]}-12-31"],
        "data_format": "csv",
    }, raw)
    with open(raw, "rb") as f:
        blob = f.read()
    if blob[:2] == b"PK":                      # zipped delivery
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            name = [n for n in z.namelist() if n.endswith(".csv")][0]
            blob = z.read(name)
    with open(target, "wb") as f:
        f.write(blob)
    os.remove(raw)
    return target


def read_era5(path, s1):
    df = pd.read_csv(path, comment="#")
    cols = {c.lower(): c for c in df.columns}

    def pick(*keys):
        for k in keys:
            for lc, c in cols.items():
                if lc == k or lc.startswith(k):
                    return df[c]
        raise KeyError(f"none of {keys} in {list(df.columns)}")
    t = pd.to_datetime(pick("valid_time", "time", "date"))
    T = pd.to_numeric(pick("t2m", "2m_temperature"), errors="coerce")
    Td = pd.to_numeric(pick("d2m", "2m_dewpoint"), errors="coerce")
    p = pd.to_numeric(pick("sp", "surface_pressure"), errors="coerce")
    T = T - 273.15 if T.median() > 100 else T
    Td = Td - 273.15 if Td.median() > 100 else Td
    p = p / 100 if p.median() > 2000 else p
    h = pd.DataFrame({"time_local": t + pd.Timedelta(hours=3), "T": T, "Td": Td, "p": p}).dropna()
    h["Tw"] = s1.wetbulb_psychrometric(h["T"], h["Td"], h["p"])
    d = h.groupby(h["time_local"].dt.normalize())["Tw"].max()
    return d


def part_b(jj):
    s1 = _load_step1()
    hom, tail, breaks = [], [], []
    for city in ALL:
        try:
            path = download_era5(city)
        except Exception as exc:
            print(f"  {city}: ERA5 download failed - {exc}")
            continue
        e = read_era5(path, s1)
        e_jjas = e[e.index.month.isin([6, 7, 8, 9])]
        e_jjas = e_jjas.groupby(e_jjas.index.year).mean()
        if city in jj:
            dif = jj[city] - e_jjas
            hom.append(break_row(f"{city} - ERA5", dif))
            for b in segment_breaks(dif):
                breaks.append({"city": city, **b})

        st = pd.read_csv(os.path.join(DATA, f"daily_qc_{city}.csv"), index_col=0, parse_dates=True)
        st = st[st["valid"].astype(str).str.lower().eq("true")]["Tw_max_qc"].dropna()
        common = st.index.intersection(e.index)
        st_c, e_c = st.loc[common], e.loc[common]
        ann = pd.DataFrame({"st": st_c.groupby(st_c.index.year).max(),
                            "e5": e_c.groupby(e_c.index.year).max()}).dropna()
        tail.append({"city": city, "days": len(common),
                     "TW99_station": st_c.quantile(0.99), "TW99_ERA5": e_c.quantile(0.99),
                     "TW99_bias": e_c.quantile(0.99) - st_c.quantile(0.99),
                     "annmax_station": ann["st"].mean(), "annmax_ERA5": ann["e5"].mean(),
                     "annmax_bias": (ann["e5"] - ann["st"]).mean(),
                     "corr_daily": np.corrcoef(st_c, e_c)[0, 1],
                     "corr_annmax": ann.corr().iloc[0, 1]})
    if hom:
        hom = pd.DataFrame(hom).round(4)
        hom.to_csv(os.path.join(RES, "homogeneity_era5.csv"), index=False)
        print("\nPart B - homogeneity against ERA5 (JJAS mean daily-max Tw):")
        print(hom.to_string(index=False))
    br = pd.DataFrame(breaks, columns=["city", "break_year", "p", "shift_C"]).round(4)
    br.to_csv(os.path.join(RES, "breaks_era5.csv"), index=False)
    print("\nAll breaks vs ERA5 (binary-segmentation Pettitt, p<0.05, segments >= 8 yr, |shift| >= 0.3 C):")
    print(br.to_string(index=False) if len(br) else "  none")
    if tail:
        tail = pd.DataFrame(tail).round(3)
        tail.to_csv(os.path.join(RES, "era5_tail_comparison.csv"), index=False)
        print("\nStation vs ERA5 upper tail (bias = ERA5 - station, C):")
        print(tail.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--era5", action="store_true")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    jj = part_a()
    if args.era5:
        part_b(jj)
    else:
        print("\n(ERA5 part skipped - run with --era5 after setting up ~/.cdsapirc)")


if __name__ == "__main__":
    main()
