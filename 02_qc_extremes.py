"""
Step 2 - Quality control of wet-bulb extremes
Run after 01_download_and_wetbulb.py, in the same folder:
    python 02_qc_extremes.py

What it does, per station:
  1. Flags isolated dew-point spikes: |Td - median(Td, +/-3 h)| > 4 C  AND  Tw exceeds its
     own +/-3 h median by > 2 C  (a single bad humidity report, not a humid air mass).
  2. Flags physically implausible reports: Td > T + 0.5, or Tw > 36 C.
  3. Builds a "supported" daily maximum: the highest hourly Tw of the day that has at
     least one OTHER report the same day within 1 C of it. Real humid-heat events last
     several hours; a lone reading does not count.
  4. Writes the top hours of each station (with neighbouring Td) for visual checking.

Outputs (folder ./data):
    qc_top_hours.csv          top 15 hourly Tw per station, with neighbours and flags
    qc_summary.csv            flags removed and record maxima before / after QC
    daily_qc_<city>.csv       daily raw max and supported max
    annual_max_qc.csv         annual maxima (raw and QC) for valid years
    hajj_window_max_qc.csv    Hajj-window maxima after QC
"""

import os
import numpy as np
import pandas as pd

OUT = "data"
# final station set:  label -> file label used in step 1
STATIONS = {
    "Jeddah": "Jeddah",        # SAI0000OEJN
    "Makkah": "Makkah_OEMK",   # SAI0000OEMK
    "Taif":   "Taif",          # SAI0000OETF
    "AlBaha": "AlBaha",        # SAI0000OEBA
    "Jizan":  "Jizan",         # SAM00041141
    "Yanbu":  "Yanbu",         # SAU040439-1
    "Mina":   "Makkah",        # SAM00041031 (validation only)
}
# neighbours used for the buddy check (mountain stations are paired only with each other)
BUDDIES = {
    "Jeddah": ["Makkah", "Mina", "Yanbu"], "Makkah": ["Jeddah", "Mina"],
    "Mina": ["Makkah", "Jeddah"], "Yanbu": ["Jeddah"],
    "Taif": ["AlBaha"], "AlBaha": ["Taif"], "Jizan": [],
}
CLIM_MARGIN = 5.0          # Td more than 5 C above the station-month 99th percentile
EPISODE_DAYS = 2           # +/- days around a removed report treated as one fault episode
BUDDY_Q = 0.99            # buddy corroborates if its daily max Tw > its month 99th pct
MIN_OBS_PER_DAY = 8
MIN_DAYS_PER_YEAR = 300
TD_SPIKE, TW_SPIKE, SUPPORT = 4.0, 2.0, 1.0


def flag_hours(h):
    h = h.sort_values("hour").set_index("hour")
    roll = dict(window="7h", center=True, min_periods=3)
    h["Td_med"] = h["Td"].rolling(**roll).median()
    h["Tw_med"] = h["Tw"].rolling(**roll).median()
    h["Td_prev"] = h["Td"].shift(1)
    h["Td_next"] = h["Td"].shift(-1)
    spike = ((h["Td"] - h["Td_med"]).abs() > TD_SPIKE) & ((h["Tw"] - h["Tw_med"]) > TW_SPIKE)
    h["flag"] = np.select(
        [h["Td"] > h["T"] + 0.5, h["Tw"] > 36, spike.fillna(False)],
        ["Td>T", "Tw>36", "Td_spike"], default="")
    return h.reset_index()


def supported_max(values, tol=SUPPORT):
    v = np.sort(np.asarray(values, float))[::-1]
    v = v[np.isfinite(v)]
    for i in range(len(v) - 1):
        if v[i] - v[i + 1] <= tol:
            return v[i]
    return np.nan


def daily(h):
    h = h.copy()
    h["date"] = h["time_local"].dt.normalize()
    good = h[h["flag"] == ""]
    g_all, g = h.groupby("date"), good.groupby("date")
    d = pd.DataFrame({
        "Tw_max_raw": g_all["Tw"].max(),
        "Tw_max_qc": g["Tw"].apply(supported_max),
        "n_obs": g["Tw"].size(),
        "has_afternoon": g["time_local"].apply(lambda s: s.dt.hour.between(12, 17).any()),
    })
    d["n_obs"] = d["n_obs"].fillna(0)
    d["valid"] = (d["n_obs"] >= MIN_OBS_PER_DAY) & d["has_afternoon"].fillna(False).astype(bool)
    return d


def climatology_and_buddy(hours):
    """Flag Td far above the station-month climatology unless a neighbour corroborates."""
    elevated = {}
    for city, h in hours.items():
        h["date"] = h["time_local"].dt.normalize()
        h["month"] = h["time_local"].dt.month
        h["Td_q99"] = h.groupby("month")["Td"].transform(lambda s: s.quantile(0.99))
        good = h[h["flag"] == ""]
        dmax = good.groupby("date")["Tw"].max()
        thr = dmax.groupby(dmax.index.month).transform(lambda s: s.quantile(BUDDY_Q))
        elevated[city] = set(dmax.index[dmax > thr])

    log = []
    for city, h in hours.items():
        cand = (h["flag"] == "") & (h["Td"] - h["Td_q99"] > CLIM_MARGIN)
        buddies = [b for b in BUDDIES.get(city, []) if b in elevated]
        corr = h["date"].apply(lambda d: any(d in elevated[b] for b in buddies))
        h.loc[cand & ~corr, "flag"] = "Td_clim"
        # contaminated episode: sensor faults come in runs, so within +/-2 days of a removed
        # report, any Td above the station-month 99th percentile is also removed
        trigger = (h["flag"] == "Td_clim") | ((h["flag"] == "Td_spike") &
                                              (h["Td"] - h["Td_q99"] > CLIM_MARGIN))
        bad_days = pd.DatetimeIndex(h.loc[trigger, "date"].unique())
        if len(bad_days):
            near = set()
            for d in bad_days:
                near.update(pd.date_range(d - pd.Timedelta(days=EPISODE_DAYS),
                                          d + pd.Timedelta(days=EPISODE_DAYS)))
            ep = (h["flag"] == "") & h["date"].isin(near) & (h["Td"] > h["Td_q99"])
            h.loc[ep, "flag"] = "Td_episode"
            print(f"{city}: contaminated-episode hours removed {int(ep.sum())}")
        for keep, lab in [(False, "removed"), (True, "kept (buddy-corroborated)")]:
            sel = h[cand & (corr == keep)].nlargest(5, "Tw")
            for _, r in sel.iterrows():
                log.append({"city": city, "decision": lab, "time_local": r["time_local"],
                            "T": r["T"], "Td": r["Td"], "Td_q99_month": round(r["Td_q99"], 1),
                            "Tw": round(r["Tw"], 1)})
        n_rm, n_keep = int((cand & ~corr).sum()), int((cand & corr).sum())
        print(f"{city}: climatological Td outliers removed {n_rm}, kept by buddy check {n_keep}")
    return pd.DataFrame(log)


def main():
    win = pd.read_csv(os.path.join(OUT, "hajj_windows.csv"), parse_dates=["start", "end"])
    tops, summ, annual, hajj = [], [], [], []
    hours = {}
    for city, label in STATIONS.items():
        path = os.path.join(OUT, f"hourly_{label}.parquet")
        if not os.path.exists(path):
            print(f"{city}: {path} not found - skipped")
            continue
        hours[city] = flag_hours(pd.read_parquet(path))

    print("\n--- climatology + buddy check ---")
    log = climatology_and_buddy(hours)
    log.to_csv(os.path.join(OUT, "qc_climatology_buddy_log.csv"), index=False)
    if len(log):
        print(log.to_string(index=False))

    for city, h in hours.items():
        top = h.nlargest(15, "Tw")[["time_local", "T", "Td", "Td_prev", "Td_next",
                                     "Td_med", "Tw", "Tw_med", "flag"]]
        top = top.round({c: 1 for c in ["T", "Td", "Td_prev", "Td_next", "Td_med", "Tw", "Tw_med"]})
        top.insert(0, "city", city)
        tops.append(top)

        d = daily(h)
        d.to_csv(os.path.join(OUT, f"daily_qc_{city}.csv"))
        dv = d[d["valid"]]
        yrs = dv.groupby(dv.index.year)
        ann = pd.DataFrame({"Tw_annmax_raw": yrs["Tw_max_raw"].max(),
                            "Tw_annmax_qc": yrs["Tw_max_qc"].max(),
                            "n_valid_days": yrs.size()})
        ann = ann[ann["n_valid_days"] >= MIN_DAYS_PER_YEAR]
        ann["date_of_max_qc"] = [dv.loc[dv.index.year == y, "Tw_max_qc"].idxmax().date()
                                 for y in ann.index]
        ann["city"] = city
        annual.append(ann.rename_axis("year").reset_index())

        for _, w in win.iterrows():
            seg = d.loc[w["start"]:w["end"]]
            if len(seg) and seg["valid"].all():
                hajj.append({"city": city, "greg_year": w["greg_year"],
                             "start": w["start"].date(), "start_doy": w["start_doy"],
                             "Tw_max_hajj_qc": seg["Tw_max_qc"].max()})

        counts = h["flag"].value_counts().to_dict()
        s = {"city": city, "hours": len(h),
             "Td_spike": counts.get("Td_spike", 0), "Td_clim": counts.get("Td_clim", 0),
             "Td_episode": counts.get("Td_episode", 0),
             "Td>T": counts.get("Td>T", 0),
             "Tw>36": counts.get("Tw>36", 0),
             "record_raw": round(dv["Tw_max_raw"].max(), 1),
             "record_qc": round(dv["Tw_max_qc"].max(), 1),
             "record_qc_date": dv["Tw_max_qc"].idxmax().date() if dv["Tw_max_qc"].notna().any() else None,
             "usable_years": len(ann)}
        summ.append(s)
        print(f"\n=== {city} ===  flags {counts}  | record raw {s['record_raw']} -> QC {s['record_qc']}"
              f" | usable years {s['usable_years']}")
        print(top.drop(columns="city").head(8).to_string(index=False))

    pd.concat(tops).to_csv(os.path.join(OUT, "qc_top_hours.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(OUT, "qc_summary.csv"), index=False)
    pd.concat(annual).to_csv(os.path.join(OUT, "annual_max_qc.csv"), index=False)
    pd.DataFrame(hajj).to_csv(os.path.join(OUT, "hajj_window_max_qc.csv"), index=False)
    print("\nSummary:")
    print(pd.DataFrame(summ).to_string(index=False))
    print("\nDone. Files are in ./data")


if __name__ == "__main__":
    main()
