"""
Step 5 - Station vs ERA5 Hajj risk: figure and summary table
Run after:
    python 03_evt_models.py                    (station, Jeddah break corrected)
    python 03_evt_models.py --source era5      (same model on ERA5)
then:
    python 05_compare_station_era5.py            (station homogenised with --adjust first)
    python 05_compare_station_era5.py last       (with --adjust last)

Outputs (folder ./results):
    fig_station_vs_era5.png       P(Hajj-window max Tw > 30.6 C), station vs ERA5, per city
    station_vs_era5_peak.csv      peak-risk Hajj year per city, both sources, both thresholds
"""

import os
import pandas as pd

import sys
ADJ = sys.argv[1] if len(sys.argv) > 1 else "first"      # first | last | none
ST, E5 = os.path.join("results", f"station_{ADJ}"), os.path.join("results", "era5")
CITIES = ["Jeddah", "Makkah", "Jizan", "Yanbu"]
THR = ["28.0", "30.6"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True)
    rows = []
    for ax, city in zip(axes.ravel(), CITIES):
        paths = {src: os.path.join(d, f"hajj_risk_{city}.csv") for src, d in [("Station", ST), ("ERA5", E5)]}
        if not all(os.path.exists(p) for p in paths.values()):
            ax.set_title(f"{city}: missing results")
            continue
        for (src, path), col in zip(paths.items(), ["#1f4e79", "#c55a11"]):
            r = pd.read_csv(path)
            x = r["greg_year"]
            ax.plot(x, r["P>30.6"], color=col, lw=1.8, label=src)
            ax.fill_between(x, r["P>30.6_lo"], r["P>30.6_hi"], color=col, alpha=0.15, lw=0)
            for t in THR:
                pk = r.loc[r[f"P>{t}"].idxmax()]
                rows.append({"city": city, "source": src, "threshold_C": float(t),
                             "peak_year": int(pk["greg_year"]), "hajj_start": pk["start"],
                             "P": pk[f"P>{t}"], "P_lo": pk[f"P>{t}_lo"], "P_hi": pk[f"P>{t}_hi"]})
        ax.set_title(city, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1)
    axes[0, 0].legend(frameon=False, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Gregorian year of Hajj")
    for ax in axes[:, 0]:
        ax.set_ylabel("P(window max Tw > 30.6 °C)")
    fig.suptitle("Hajj-window humid-heat risk: station records vs ERA5 (SSP2-4.5; 90% intervals)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join("results", f"fig_station_vs_era5_{ADJ}.png"), dpi=200)

    t = pd.DataFrame(rows)
    t.round(3).to_csv(os.path.join("results", f"station_vs_era5_peak_{ADJ}.csv"), index=False)
    wide = t.pivot_table(index=["city", "threshold_C"], columns="source", values="P").round(2)
    print("Peak Hajj-window exceedance probability, station vs ERA5:")
    print(wide.to_string())


if __name__ == "__main__":
    main()
