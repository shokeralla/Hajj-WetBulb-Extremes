"""
Step 3 - Extreme-value models for wet-bulb temperature and Hajj-window risk
Run after 02_qc_extremes.py, in the same folder:
    pip install scipy matplotlib
    python 03_evt_models.py               # 300 bootstrap replicates (default)
    python 03_evt_models.py --boot 1000   # final run for the paper
    python 03_evt_models.py --covariate year   # old behaviour: linear trend in time

Model A - annual maxima (classical return levels)
    GEV stationary vs GEV with location linear in time (per decade); likelihood-ratio test.
    Return levels (10, 50, 100 yr) and annual exceedance probabilities at 2025 and 2050.

Model B - moving-window (Hajj) model
    Each year is cut into non-overlapping 6-day blocks (the length of the Hajj, 8-13 Dhu
    al-Hijjah). Block maxima of daily max Tw follow a GEV whose parameters vary smoothly
    with season and time:
        mu(d, g)     = b0 + b1 cos(w d) + b2 sin(w d) + b3 cos(2 w d) + b4 sin(2 w d) + b5 g
        g            = smoothed global mean surface temperature anomaly (NASA GISTEMP, C);
                       b5 = change in Tw extremes per 1 C of global warming
        log s(d, t)  = c0 + c1 cos(w d) + c2 sin(w d)
        xi           = constant,        w = 2 pi / 365.25,  d = block mid-day of year
    Because the Hajj moves ~11 days earlier each year, its risk is obtained by evaluating
    the fitted GEV at the Hajj dates of each future year (Umm al-Qura calendar).
    Uncertainty: block bootstrap over years (resamples whole years, keeps within-year
    dependence).

Thresholds: 28 C (common heat-stress threshold), 30.6 C (Vecellio et al. warm-humid limit),
            32 C, 35 C (Sherwood-Huber theoretical limit).

Outputs (folder ./results):
    annual_gev.csv               parameters, LRT, return levels with 90% bootstrap CIs
    window_gev_params.csv        moving-window model coefficients
    hajj_risk_<city>.csv         per Hajj year: P(window max > threshold) with 90% CIs
    hajj_validation.csv          PIT of observed past Hajj-window maxima
    fig_hajj_risk.png            exceedance probability of 30.6 C over Hajj years
"""

import argparse
import importlib.util
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

DATA, RES = "data", "results"
CITIES = ["Jeddah", "Makkah", "Jizan", "Yanbu"]       # coastal stations (mountain stations
                                                     # Taif/AlBaha failed homogeneity vs ERA5)
# breaks against ERA5 are read from results/breaks_era5.csv (step 4); this is the fallback
ADJUST_FALLBACK = {"Jeddah": [(2013, -0.70)]}     # city -> [(break_year, shift after-before)]
MIN_DAYS_PER_YEAR = 300
THRESHOLDS = [28.0, 30.6, 32.0, 35.0]
BLOCK = 6
W = 2 * np.pi / 365.25
REF_YEARS = [2025, 2050]
FUTURE = (2026, 2060)
GISTEMP_URL = "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
# warming rates after 2025 (C/decade), approximating IPCC AR6 assessed GSAT for 2041-2060:
# SSP1-2.6 ~1.7 C, SSP2-4.5 ~2.0 C, SSP3-7.0 ~2.1 C above 1850-1900 (from ~1.35 C now)
SCENARIOS = {"ssp126": 0.14, "ssp245": 0.26, "ssp370": 0.30}
COVARIATE = "gmst"


def load_gmst(y0=1970, y1=2060):
    """Smoothed annual GMST anomaly (GISTEMP v4) and scenario extensions to y1."""
    path = os.path.join(DATA, "GLB.Ts+dSST.csv")
    if not os.path.exists(path):
        import requests
        print(f"downloading {GISTEMP_URL}")
        r = requests.get(GISTEMP_URL, timeout=120)
        r.raise_for_status()
        open(path, "wb").write(r.content)
    g = pd.read_csv(path, skiprows=1, na_values=["***", "****"])
    g = g[["Year", "J-D"]].dropna()
    g["Year"] = g["Year"].astype(int)
    g = g.set_index("Year")["J-D"].astype(float)
    smooth = g.rolling(9, center=True, min_periods=5).mean()
    last = int(smooth.dropna().index.max())
    base = smooth[last]
    out = {}
    for name, rate in SCENARIOS.items():
        s2 = smooth.copy()
        for yr in range(last + 1, y1 + 1):
            s2[yr] = base + rate * (yr - last) / 10
        out[name] = s2.loc[y0:y1]
    return out, last


def pettitt(x):
    """Pettitt change-point test: returns (index of change, approximate p-value)."""
    x = np.asarray(x, float)
    n = len(x)
    U = np.array([np.sign(x[k + 1:, None] - x[None, :k + 1]).sum() for k in range(n - 1)])
    K = np.abs(U).max()
    return int(np.abs(U).argmax()) + 1, min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2)))


# ------------------------------------------------------------------ GEV core
def gev_nll(y, mu, sigma, xi):
    if np.any(sigma <= 0):
        return 1e10
    z = (y - mu) / sigma
    if abs(xi) < 1e-6:
        return np.sum(np.log(sigma) + z + np.exp(-z))
    t = 1 + xi * z
    if np.any(t <= 0):
        return 1e10
    return np.sum(np.log(sigma) + (1 + 1 / xi) * np.log(t) + t ** (-1 / xi))


def gev_cdf(u, mu, sigma, xi):
    z = (u - mu) / sigma
    if abs(xi) < 1e-6:
        return np.exp(-np.exp(-z))
    t = np.maximum(1 + xi * z, 0)
    with np.errstate(divide="ignore"):
        return np.where(t > 0, np.exp(-t ** (-1 / xi)), 0.0 if xi > 0 else 1.0)


def gev_quantile(p, mu, sigma, xi):
    yp = -np.log(p)
    if abs(xi) < 1e-6:
        return mu - sigma * np.log(yp)
    return mu + sigma / xi * (yp ** (-xi) - 1)


def _fit(nll, x0, fast=False):
    best = None
    for method in (["Nelder-Mead"] if fast else ["Nelder-Mead", "Powell"]):
        r = minimize(nll, x0, method=method, options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-8}
                     if method == "Nelder-Mead" else {"maxiter": 20000})
        if best is None or r.fun < best.fun:
            best, x0 = r, r.x
    return best


# ------------------------------------------------------------------ Model A
def fit_annual(y, g):
    m, s = y.mean(), y.std() * 0.78
    st = _fit(lambda p: gev_nll(y, p[0], np.exp(p[1]), p[2]), [m - 0.45 * s, np.log(s), -0.1])
    ns = _fit(lambda p: gev_nll(y, p[0] + p[1] * g, np.exp(p[2]), p[3]),
              [st.x[0], 0.0, st.x[1], st.x[2]])
    lr = 2 * (st.fun - ns.fun)
    return st, ns, lr, chi2.sf(lr, 1)


def upper_end(mu, sig, xi):
    return mu - sig / xi if xi < 0 else np.inf


def annual_summary(st, ns, use_trend, g_ref):
    out = {}
    for ref, gr in g_ref.items():
        if use_trend:
            mu, sig, xi = ns.x[0] + ns.x[1] * gr, np.exp(ns.x[2]), ns.x[3]
        else:
            mu, sig, xi = st.x[0], np.exp(st.x[1]), st.x[2]
        for T in [10, 50, 100]:
            out[f"RL{T}_{ref}"] = gev_quantile(1 - 1 / T, mu, sig, xi)
        for u in THRESHOLDS:
            out[f"P>{u}_{ref}"] = 1 - float(gev_cdf(u, mu, sig, xi))
        out[f"upper_end_{ref}"] = upper_end(mu, sig, xi)
    return out


# ------------------------------------------------------------------ Model B
def design(d, g):
    return (np.column_stack([np.ones_like(d), np.cos(W * d), np.sin(W * d),
                             np.cos(2 * W * d), np.sin(2 * W * d), g]),
            np.column_stack([np.ones_like(d), np.cos(W * d), np.sin(W * d)]))


def fit_window(blocks, x0=None, fast=False):
    y, d, g = blocks["y"].values, blocks["d"].values, blocks["g"].values
    Xm, Xs = design(d, g)
    if x0 is None:
        b, *_ = np.linalg.lstsq(Xm, y, rcond=None)
        r = y - Xm @ b
        x0 = np.r_[b - 0.45 * r.std() * 0.78 * np.r_[1, 0, 0, 0, 0, 0],
                   np.log(r.std() * 0.78), 0, 0, -0.1]

    def nll(p):
        return gev_nll(y, Xm @ p[:6], np.exp(Xs @ p[6:9]), p[9])
    return _fit(nll, x0, fast)


def window_params(p, d, g):
    d = np.atleast_1d(np.asarray(d, float))
    g = np.broadcast_to(np.asarray(g, float), d.shape)
    Xm, Xs = design(d, g)
    return Xm @ p[:6], np.exp(Xs @ p[6:9]), p[9]


def make_blocks(daily):
    dd = daily[daily["valid"] & daily["Tw_max_qc"].notna()].copy()
    dd["year"] = dd.index.year
    dd["doy"] = dd.index.dayofyear
    dd["blk"] = (dd["doy"] - 1) // BLOCK
    g = dd.groupby(["year", "blk"])
    b = pd.DataFrame({"y": g["Tw_max_qc"].max(), "n": g.size(),
                      "d": g["doy"].mean()}).reset_index()
    return b[b["n"] >= BLOCK - 1].drop(columns="n")


def seasonal_peak_endpoint(p, g):
    d = np.arange(1, 366, dtype=float)
    mu, sg, xi = window_params(p, d, g)
    i = int(np.argmax(mu))
    return int(d[i]), upper_end(mu[i], sg[i], xi)


# ------------------------------------------------------------------ data access
def load_daily(city, source, adjust):
    """Daily max Tw (column Tw_max_qc, boolean valid) from the station or from ERA5."""
    if source == "era5":
        spec = importlib.util.spec_from_file_location("s4", "04_homogeneity_era5.py")
        s4 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(s4)
        s1 = s4._load_step1()
        e = s4.read_era5(os.path.join(DATA, "era5", f"era5_{city}.csv"), s1)
        e = e[(e.index.year >= 1979) & (e.index.year <= 2025)]
        return pd.DataFrame({"Tw_max_qc": e.values, "valid": True}, index=e.index)
    d = pd.read_csv(os.path.join(DATA, f"daily_qc_{city}.csv"), index_col=0, parse_dates=True)
    d["valid"] = d["valid"].astype(str).str.lower().eq("true")
    brk = load_breaks().get(city, [])
    if adjust in ("first", "last"):
        for year, shift in brk:
            cut = d.index >= pd.Timestamp(f"{year}-01-01")
            if adjust == "first":      # earliest segment taken as correct: move later data
                d.loc[cut, "Tw_max_qc"] -= shift
            else:                      # latest segment taken as correct: move earlier data
                d.loc[~cut, "Tw_max_qc"] += shift
    elif adjust == "truncate" and brk:
        d = d[d.index < pd.Timestamp(f"{brk[-1][0]}-01-01")]
    return d


def load_breaks():
    path = os.path.join("results", "breaks_era5.csv")
    if not os.path.exists(path):
        return ADJUST_FALLBACK
    b = pd.read_csv(path)
    return {c: list(zip(g["break_year"].astype(int), g["shift_C"])) for c, g in b.groupby("city")}


def annual_from_daily(d):
    dv = d[d["valid"] & d["Tw_max_qc"].notna()]
    g = dv.groupby(dv.index.year)["Tw_max_qc"]
    a = pd.DataFrame({"Tw_annmax_qc": g.max(), "n": g.size()})
    a = a[a["n"] >= MIN_DAYS_PER_YEAR]
    return a.rename_axis("year").reset_index()


def hajj_from_daily(d, win):
    rows = []
    for _, w in win.iterrows():
        seg = d.loc[w["start"]:w["end"]]
        if len(seg) >= BLOCK - 1 and seg["valid"].all():
            rows.append({"greg_year": w["greg_year"], "start_doy": w["start_doy"],
                         "Tw_max_hajj_qc": seg["Tw_max_qc"].max()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--covariate", choices=["gmst", "year"], default=COVARIATE)
    ap.add_argument("--source", choices=["station", "era5"], default="station")
    ap.add_argument("--adjust", choices=["first", "last", "truncate", "none"], default="first",
                    help="homogenisation against ERA5 breaks: first = earliest segment correct, "
                         "last = latest segment correct")
    ap.add_argument("--cities", nargs="*", default=CITIES)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    global RES
    RES = os.path.join("results", args.source if args.source == "era5" else f"station_{args.adjust}")
    os.makedirs(RES, exist_ok=True)
    print(f"source={args.source} | homogeneity treatment={args.adjust} | cities={args.cities} | "
          f"output -> {RES}")
    if args.source == "station" and args.adjust != "none":
        print("breaks applied:", {c: b for c, b in load_breaks().items() if c in args.cities} or "none")

    if args.covariate == "gmst":
        gm, last_obs = load_gmst()
        print(f"GMST covariate: GISTEMP v4, 9-yr smoothed, observed to {last_obs}; scenarios "
              + ", ".join(f"{k} {v:.2f} C/decade" for k, v in SCENARIOS.items()))

        def cov(years, scen="ssp245"):
            return gm[scen].reindex(np.asarray(years, int)).values
        unit = "C per C GMST"
    else:
        def cov(years, scen=None):
            return (np.asarray(years, float) - 2000) / 10
        unit = "C/decade"
    scen_list = list(SCENARIOS) if args.covariate == "gmst" else ["year"]
    g_ref = {r: float(cov([r])[0]) for r in REF_YEARS}

    win = pd.read_csv(os.path.join(DATA, "hajj_windows.csv"), parse_dates=["start", "end"])
    fut = win[win["greg_year"].between(*FUTURE)].copy()
    fut["d"] = fut["start_doy"] + (BLOCK - 1) / 2

    rows_a, rows_b, valid_rows, homog, curves = [], [], [], [], {}
    jjas_store = {}
    for city in args.cities:
        daily = load_daily(city, args.source, args.adjust)
        a = annual_from_daily(daily)
        if len(a) < 15:
            print(f"{city}: too few years - skipped")
            continue
        y, t = a["Tw_annmax_qc"].values, a["year"].values.astype(int)
        g_obs = cov(t)

        # ---------- homogeneity (Pettitt) on annual maxima and on JJAS mean of daily max Tw
        dv = daily[daily["valid"]]
        jjas = dv[dv.index.month.isin([6, 7, 8, 9])].groupby(lambda x: x.year)["Tw_max_qc"].mean()
        jjas_store[city] = jjas
        k1, p1 = pettitt(y)
        k2, p2 = pettitt(jjas.values)
        homog.append({"city": city, "annmax_change_year": int(t[k1]), "annmax_p": p1,
                      "jjas_mean_change_year": int(jjas.index[k2]), "jjas_mean_p": p2,
                      "jjas_mean_before": jjas.iloc[:k2].mean(), "jjas_mean_after": jjas.iloc[k2:].mean()})

        # ---------- Model A
        st, ns, lr, p = fit_annual(y, g_obs)
        use_trend = p < 0.05
        point = annual_summary(st, ns, use_trend, g_ref)
        boots = []
        for _ in range(args.boot):
            i = rng.integers(0, len(y), len(y))
            s_b, n_b, _, _ = fit_annual(y[i], g_obs[i])
            boots.append(annual_summary(s_b, n_b, use_trend, g_ref))
        bdf = pd.DataFrame(boots).replace(np.inf, np.nan)
        ra = {"city": city, "n_years": len(y), "years": f"{t.min()}-{t.max()}",
              "xi_stat": st.x[2], "xi_trend": ns.x[3], f"trend ({unit})": ns.x[1],
              "LR": lr, "p_trend": p, "model": "trend" if use_trend else "stationary"}
        for k, v in point.items():
            ra[k] = v
            ra[k + "_lo"], ra[k + "_hi"] = bdf[k].quantile([0.05, 0.95])
        rows_a.append(ra)
        print(f"\n=== {city} ===")
        print(f"  annual GEV: xi={st.x[2]:.3f}, trend {ns.x[1]:+.2f} {unit} (p={p:.3f}) | "
              f"RL100(2025)={point['RL100_2025']:.1f} C | upper end(2025)={point['upper_end_2025']:.1f} C")

        # ---------- Model B
        blocks = make_blocks(daily)
        blocks["g"] = cov(blocks["year"].values)
        blocks = blocks.dropna(subset=["g"])
        fb = fit_window(blocks)
        pb = fb.x
        pk_doy, ue25 = seasonal_peak_endpoint(pb, g_ref[2025])
        _, ue50 = seasonal_peak_endpoint(pb, g_ref[2050])
        rows_b.append({"city": city, "n_blocks": len(blocks), "nll": fb.fun,
                       **{f"b{i}": pb[i] for i in range(6)},
                       **{f"c{i}": pb[6 + i] for i in range(3)}, "xi": pb[9],
                       "peak_doy": pk_doy, "upper_end_2025": ue25, "upper_end_2050": ue50})

        risk = fut[["hijri_year", "greg_year", "start", "end"]].copy()
        for sc in scen_list:
            mu, sg, xi = window_params(pb, fut["d"].values, cov(fut["greg_year"].values, sc))
            tag = "" if sc in ("ssp245", "year") else f"_{sc}"
            for u in THRESHOLDS:
                risk[f"P>{u}{tag}"] = 1 - gev_cdf(u, mu, sg, xi)
            if not tag:
                risk["median_window_max"] = gev_quantile(0.5, mu, sg, xi)

        years = blocks["year"].unique()
        gf = cov(fut["greg_year"].values)
        bstore, bslope = {u: [] for u in THRESHOLDS}, []
        for _ in range(args.boot):
            pick = rng.choice(years, len(years), replace=True)
            bb = pd.concat([blocks[blocks["year"] == yy] for yy in pick])
            fbb = fit_window(bb, x0=pb, fast=True)
            bslope.append(fbb.x[5])
            m2, s2, x2 = window_params(fbb.x, fut["d"].values, gf)
            for u in THRESHOLDS:
                bstore[u].append(1 - gev_cdf(u, m2, s2, x2))
        for u in THRESHOLDS:
            arr = np.vstack(bstore[u])
            risk[f"P>{u}_lo"], risk[f"P>{u}_hi"] = np.quantile(arr, [0.05, 0.95], axis=0)
        rows_b[-1]["b5_lo"], rows_b[-1]["b5_hi"] = np.quantile(bslope, [0.05, 0.95])
        risk.round({c: 4 for c in risk.columns if c.startswith(("P>", "median"))}).to_csv(
            os.path.join(RES, f"hajj_risk_{city}.csv"), index=False)
        curves[city] = risk

        ph = hajj_from_daily(daily, win).dropna(subset=["Tw_max_hajj_qc"])
        ph = ph[ph["greg_year"].isin(blocks["year"].unique())]
        if len(ph):
            m3, s3, x3 = window_params(pb, ph["start_doy"].values + (BLOCK - 1) / 2,
                                       cov(ph["greg_year"].values))
            pit = gev_cdf(ph["Tw_max_hajj_qc"].values, m3, s3, x3)
            for (_, r), q in zip(ph.iterrows(), pit):
                valid_rows.append({"city": city, "greg_year": r["greg_year"],
                                   "observed": r["Tw_max_hajj_qc"], "PIT": q})
        top = risk.sort_values("P>30.6", ascending=False).head(3)
        lo, hi = rows_b[-1]["b5_lo"], rows_b[-1]["b5_hi"]
        print(f"  window GEV: xi={pb[9]:.3f}, trend {pb[5]:+.2f} {unit} [90% {lo:+.2f}, {hi:+.2f}] | "
              f"upper end at seasonal peak (doy {pk_doy}): 2025 {ue25:.1f} C, 2050 {ue50:.1f} C")
        print("  riskiest Hajj years for 30.6 C: " + ", ".join(
            f"{int(r.greg_year)} ({r['P>30.6']:.2f} [{r['P>30.6_lo']:.2f}-{r['P>30.6_hi']:.2f}])"
            for _, r in top.iterrows()))

    pd.DataFrame(rows_a).round(4).to_csv(os.path.join(RES, "annual_gev.csv"), index=False)
    pd.DataFrame(rows_b).round(5).to_csv(os.path.join(RES, "window_gev_params.csv"), index=False)
    pd.DataFrame(valid_rows).round(4).to_csv(os.path.join(RES, "hajj_validation.csv"), index=False)
    pd.DataFrame(homog).round(4).to_csv(os.path.join(RES, "homogeneity_pettitt.csv"), index=False)
    # relative homogeneity: Pettitt on the difference between neighbouring stations, which
    # removes the shared climate signal (a trend alone does not produce a step here)
    rel = []
    for a_, b_ in [("Makkah", "Jeddah"), ("Yanbu", "Jeddah"), ("Taif", "AlBaha"), ("Jizan", "Jeddah")]:
        if a_ in jjas_store and b_ in jjas_store:
            dif = (jjas_store[a_] - jjas_store[b_]).dropna()
            if len(dif) >= 15:
                k, pv = pettitt(dif.values)
                rel.append({"pair": f"{a_}-{b_}", "n_years": len(dif),
                            "change_year": int(dif.index[k]), "p": pv,
                            "shift_C": dif.iloc[k:].mean() - dif.iloc[:k].mean()})
    if rel:
        rel = pd.DataFrame(rel).round(4)
        rel.to_csv(os.path.join(RES, "homogeneity_relative.csv"), index=False)
        print("\nRelative homogeneity (Pettitt on neighbour differences of JJAS mean daily-max Tw):")
        print(rel.to_string(index=False))
    _plot(curves)
    print("\nDone. Results are in ./results")


def _plot(curves):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for city, r in curves.items():
        x = r["greg_year"].values
        ax.plot(x, r["P>30.6"], marker="o", ms=3, label=city)
        ax.fill_between(x, r["P>30.6_lo"], r["P>30.6_hi"], alpha=0.12)
    ax.set_xlabel("Gregorian year of Hajj")
    ax.set_ylabel("P(Hajj-window max Tw > 30.6 °C)")
    ax.set_title("Central warming pathway (SSP2-4.5); shading = 90% block-bootstrap interval", fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_hajj_risk.png"), dpi=200)


if __name__ == "__main__":
    main()
