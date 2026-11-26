# -*- coding: utf-8 -*-
"""
25_Severity_dose_response.py
Dose-response of post-fire recovery to fire severity (continuous), with the 2021 megafires separated.

Severity (patch level) = 1 - control-adjusted NBR ratio at k=+1 (mean over the patch cells).  Because it comes from the
first post-fire year, outcomes are taken at k >= 2 (NDVI and NBR) so that severity and outcome are not the same number;
NDVI is also a different index from NBR.  Regression to the mean is still possible and is stated as a limit.

Outputs
  A  dose-response table: 8 severity bins -> median NDVI/NBR ratio at +2, +3, +5, share below 0.90 at +3, KM recovery at +3
  B  regression of the ratio at +3 (and +5) on severity (linear + quadratic), a 2021 indicator and its interaction with
     severity, elevation, patch size and fire order; predicted curves for 2021 vs other years with bootstrap CIs
  C  2021 versus other years in severity terciles
  D  ESRI forest -> non-tree excess (script 24 design) by severity quintile and as a weighted slope per 0.1 of severity
  E  description of the 2021 fires

Needs 21_*, 22_*, 23_*, 24_* in the same folder.
Usage: python 25_Severity_dose_response.py [--wilayas A,B,...] [--selftest]
"""
import os, sys, glob, datetime, warnings, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("forest24", os.path.join(HERE, "24_Forest_to_shrub_robustness.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
N, R, E = S.N, S.R, S.E

OUT_ROOT = r"C:\Users\User25\Desktop\VEGETATION est\Severity_dose_response"
KS, NDVI_YEARS = E.KS, E.NDVI_YEARS
IK = {k: KS.index(k) for k in KS}
NBOOT = 600
MEGA_YEAR = 2021
SEV_GRID = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75]


def log(*a):
    E.log(*a)


# ----------------------------------------------------------------------------
def join_rows(rows_nd, rows_nb):
    sev = {}
    for r in rows_nb:
        sev[(r["wilaya"], r["year"], r["label"], r["n"])] = r
    out = []
    for r in rows_nd:
        k = (r["wilaya"], r["year"], r["label"], r["n"])
        if k not in sev:
            continue
        b = sev[k]
        s = 1.0 - b["a"][IK[1]]
        if np.isnan(s):
            continue
        out.append({"wilaya": r["wilaya"], "year": r["year"], "n": r["n"], "label": r["label"], "ncells": r["ncells"],
                    "elev": r["elev"], "sev": float(s), "aN": r["a"], "aB": b["a"]})
    return out


def design(rows, sev_override=None):
    X = []
    for r in rows:
        s = r["sev"]
        f21 = 1.0 if r["year"] == MEGA_YEAR else 0.0
        X.append([1.0, s, s * s, f21, s * f21, (r["elev"] - 300.0) / 100.0 if not np.isnan(r["elev"]) else np.nan,
                  np.log(max(r["ncells"], 1)), float(r["n"] == "n=2"), float(r["n"] == "n=3+")])
    return np.array(X, float)


NAMES = ["intercept", "severity", "severity^2", "fires of 2021", "severity x 2021", "elevation (per 100 m)", "log(cells in patch)", "fire order 2", "fire order 3+"]


def fit_predict(rows, outcome, k, nboot=NBOOT, seed=9):
    X = design(rows)
    y = np.array([r[outcome][IK[k]] for r in rows], float)
    ok = ~np.isnan(y) & ~np.any(np.isnan(X), axis=1)
    X, y = X[ok], y[ok]
    if len(y) < 60:
        return None
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    mean_e, mean_l = X[:, 5].mean(), X[:, 6].mean()

    def pred(b):
        out = {}
        for grp, f in (("other", 0.0), ("2021", 1.0)):
            for s in SEV_GRID:
                x = np.array([1.0, s, s * s, f, s * f, mean_e, mean_l, 0.0, 0.0])
                out[(grp, s)] = float(x @ b)
        return out
    p0 = pred(beta)
    rng = np.random.default_rng(seed)
    bs, pb = [], []
    for _ in range(nboot):
        i = rng.integers(0, len(y), len(y))
        b = np.linalg.lstsq(X[i], y[i], rcond=None)[0]
        bs.append(b)
        pb.append(pred(b))
    bs = np.array(bs)
    lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
    pci = {k_: (np.percentile([d[k_] for d in pb], 2.5), np.percentile([d[k_] for d in pb], 97.5)) for k_ in p0}
    return {"beta": beta, "lo": lo, "hi": hi, "n": len(y), "pred": p0, "pci": pci}


def dose_table(rows, nb=8):
    sev = np.array([r["sev"] for r in rows])
    edges = np.quantile(sev, np.linspace(0, 1, nb + 1))
    tab = []
    for i in range(nb):
        lo, hi = edges[i], edges[i + 1]
        sel = [r for r in rows if (r["sev"] >= lo) and (r["sev"] <= hi if i == nb - 1 else r["sev"] < hi)]
        if len(sel) < 8:
            continue
        MN = np.array([r["aN"] for r in sel]); MB = np.array([r["aB"] for r in sel])
        stn, stb = E.stats_from_M(MN), E.stats_from_M(MB)
        tab.append({"bin": i + 1, "sev_lo": round(lo, 3), "sev_hi": round(hi, 3), "patches": len(sel), "cells": int(sum(r["ncells"] for r in sel)),
                    "NDVI_k2": round(stn["med_2"], 3), "NDVI_k3": round(stn["med_3"], 3), "NDVI_k5": round(stn["med_5"], 3),
                    "NDVI_below90_k3_pct": round(100 * stn["below90_k3"], 1), "NDVI_KM3_pct": round(100 * stn["km_3"], 1),
                    "NBR_k2": round(stb["med_2"], 3), "NBR_k3": round(stb["med_3"], 3), "NBR_k5": round(stb["med_5"], 3),
                    "NBR_below90_k3_pct": round(100 * stb["below90_k3"], 1), "NBR_KM3_pct": round(100 * stb["km_3"], 1)})
    return tab


def med_ci(v, nboot=NBOOT, seed=4):
    return R.med_ci(v, nboot=nboot, seed=seed)


def weighted_slope(recs, h=3, nboot=NBOOT, seed=8):
    sel = [r for r in recs if r["n"][h] > 0 and not np.isnan(r["sev"])]
    if len(sel) < 30:
        return None
    s = np.array([r["sev"] for r in sel]); n = np.array([r["n"][h] for r in sel], float)
    y = np.array([(r["obs"][h] - r["expm"][h]) / r["n"][h] for r in sel])
    def fit(i):
        w = n[i]; X = np.column_stack([np.ones(len(i)), s[i]])
        W = np.sqrt(w)
        return np.linalg.lstsq(X * W[:, None], y[i] * W, rcond=None)[0]
    b0 = fit(np.arange(len(sel)))
    rng = np.random.default_rng(seed)
    bs = np.array([fit(rng.integers(0, len(sel), len(sel))) for _ in range(nboot)])
    return {"n_patches": len(sel), "intercept_pp": 100 * b0[0], "slope_pp_per_0.1": 100 * 0.1 * b0[1],
            "lo": 100 * 0.1 * np.percentile(bs[:, 1], 2.5), "hi": 100 * 0.1 * np.percentile(bs[:, 1], 97.5)}


# ----------------------------------------------------------------------------
def build_report(joined, esri, wil):
    L = ["SEVERITY DOSE-RESPONSE REPORT (%s)  wilayas: %s" % (datetime.date.today(), ", ".join(wil)), ""]
    tabs = {}
    L.append("Patches with severity (all fire orders, fires 2006-2022): %d" % len(joined))
    sv = np.array([r["sev"] for r in joined])
    L.append("Severity (1 - NBR ratio at +1): median %.2f, quartiles %.2f / %.2f, 90th percentile %.2f" % (np.median(sv), *np.percentile(sv, [25, 75]), np.percentile(sv, 90)))
    L.append("")
    L.append("A. Dose-response table (8 equal-count severity bins)")
    dt = dose_table(joined)
    tabs["A_dose_table"] = dt
    for r in dt:
        L.append("  bin %d sev %.2f-%.2f (%d patches): NDVI +2 %.3f, +3 %.3f, +5 %.3f, <0.90 at +3: %.0f%%, KM3 %.0f%% | NBR +2 %.3f, +3 %.3f, +5 %.3f, <0.90 at +3: %.0f%%, KM3 %.0f%%"
                 % (r["bin"], r["sev_lo"], r["sev_hi"], r["patches"], r["NDVI_k2"], r["NDVI_k3"], r["NDVI_k5"], r["NDVI_below90_k3_pct"], r["NDVI_KM3_pct"],
                    r["NBR_k2"], r["NBR_k3"], r["NBR_k5"], r["NBR_below90_k3_pct"], r["NBR_KM3_pct"]))
    L.append("")
    L.append("B. Regression of the ratio at +k (bootstrap CI over patches; ignores spatial clustering)")
    fits = {}
    for outcome, label in (("aN", "NDVI"), ("aB", "NBR")):
        for k in (3, 5):
            res = fit_predict(joined, outcome, k)
            if res is None:
                L.append("  %s at +%d: too few patches" % (label, k))
                continue
            fits[(label, k)] = res
            L.append("  %s ratio at +%d (n=%d):" % (label, k, res["n"]))
            tabrows = []
            for i, nm in enumerate(NAMES):
                L.append("     %-24s %+.3f  (%+.3f to %+.3f)" % (nm, res["beta"][i], res["lo"][i], res["hi"][i]))
                tabrows.append({"outcome": label, "k": k, "term": nm, "coef": round(float(res["beta"][i]), 4), "ci_lo": round(float(res["lo"][i]), 4), "ci_hi": round(float(res["hi"][i]), 4), "n": res["n"]})
            tabs["B_reg_%s_k%d" % (label, k)] = tabrows
            L.append("     predicted ratio (mean elevation and patch size, fire order 1):")
            pr = []
            for s in SEV_GRID:
                a, b_ = res["pred"][("other", s)], res["pred"][("2021", s)]
                ca, cb = res["pci"][("other", s)], res["pci"][("2021", s)]
                L.append("        severity %.2f: other years %.3f (%.3f-%.3f) | 2021 %.3f (%.3f-%.3f)" % (s, a, ca[0], ca[1], b_, cb[0], cb[1]))
                pr.append({"outcome": label, "k": k, "severity": s, "other": round(a, 4), "other_lo": round(ca[0], 4), "other_hi": round(ca[1], 4),
                           "y2021": round(b_, 4), "y2021_lo": round(cb[0], 4), "y2021_hi": round(cb[1], 4)})
            tabs["B_pred_%s_k%d" % (label, k)] = pr
    L.append("")
    L.append("C. Fires of 2021 versus other years, by severity tercile (median ratio at +3, 95% CI)")
    q = np.quantile(sv, [1 / 3, 2 / 3])
    crow = []
    for nm, lo, hi in (("low", -9, q[0]), ("medium", q[0], q[1]), ("high", q[1], 9)):
        for grp, test in (("2021", lambda r: r["year"] == MEGA_YEAR), ("other", lambda r: r["year"] != MEGA_YEAR)):
            sel = [r for r in joined if test(r) and ((r["sev"] <= hi) if nm == "low" else (lo < r["sev"] <= hi))]
            mn = med_ci([r["aN"][IK[3]] for r in sel]); mb = med_ci([r["aB"][IK[3]] for r in sel])
            L.append("  %-6s severity, %-5s: patches %3d | NDVI %.3f (%.3f-%.3f) | NBR %.3f (%.3f-%.3f)" % (nm, grp, len(sel), mn[0], mn[1], mn[2], mb[0], mb[1], mb[2]))
            crow.append({"severity": nm, "group": grp, "patches": len(sel), "NDVI_med": round(mn[0], 4), "NDVI_lo": round(mn[1], 4), "NDVI_hi": round(mn[2], 4),
                         "NBR_med": round(mb[0], 4), "NBR_lo": round(mb[1], 4), "NBR_hi": round(mb[2], 4)})
    tabs["C_2021_vs_other"] = crow
    L.append("")
    L.append("D. ESRI forest -> non-tree excess (stable-forest start) by severity quintile (matched controls)")
    if esri:
        esv = np.array([r["sev"] for r in esri if not np.isnan(r["sev"])])
        eq = np.quantile(esv, np.linspace(0, 1, 6))
        drow = []
        for h in (2, 3, 4):
            L.append("  horizon +%d:" % h)
            for i in range(5):
                sel = [r for r in esri if not np.isnan(r["sev"]) and r["sev"] >= eq[i] and (r["sev"] <= eq[i + 1] if i == 4 else r["sev"] < eq[i + 1])]
                rr = S.excess(sel, h, "expm")
                L.append("     quintile %d (sev %.2f-%.2f): %s" % (i + 1, eq[i], eq[i + 1], S.fmt(rr)))
                if rr:
                    drow.append({"horizon": h, "quintile": i + 1, "sev_lo": round(eq[i], 3), "sev_hi": round(eq[i + 1], 3), **{k_: round(v, 2) if isinstance(v, float) else v for k_, v in rr.items()}})
        tabs["D_esri_by_severity"] = drow
        for h in (3, 5):
            ws = weighted_slope(esri, h)
            if ws:
                L.append("  weighted slope at +%d (patches %d): excess non-tree changes by %+.1f pp per +0.1 severity (95%% CI %+.1f to %+.1f)" % (h, ws["n_patches"], ws["slope_pp_per_0.1"], ws["lo"], ws["hi"]))
        for nm, test in (("fires of 2021", lambda r: r["year"] == MEGA_YEAR), ("other years", lambda r: r["year"] != MEGA_YEAR)):
            sub = [r for r in esri if test(r)]
            for h in (3,):
                L.append("  %s, horizon +%d: %s" % (nm, h, S.fmt(S.excess(sub, h, "expm"))))
    else:
        L.append("  ESRI analysis not available")
    L.append("")
    L.append("E. The 2021 fires")
    f21 = [r for r in joined if r["year"] == MEGA_YEAR]
    oth = [r for r in joined if r["year"] != MEGA_YEAR]
    if f21:
        cells21 = sum(r["ncells"] for r in f21)
        L.append("  patches %d, burned cells in analysed patches %d (%.0f km2 at 250 m)" % (len(f21), cells21, cells21 * 0.0625))
        L.append("  severity median %.2f (other years %.2f); share of patches with severity > 0.30: %.0f%% (other years %.0f%%)"
                 % (np.median([r["sev"] for r in f21]), np.median([r["sev"] for r in oth]),
                    100 * np.mean([r["sev"] > 0.3 for r in f21]), 100 * np.mean([r["sev"] > 0.3 for r in oth])))
        L.append("  median patch size (cells): 2021 %d, other years %d" % (np.median([r["ncells"] for r in f21]), np.median([r["ncells"] for r in oth])))
        byw = {}
        for r in f21:
            byw[r["wilaya"]] = byw.get(r["wilaya"], 0) + r["ncells"]
        L.append("  cells by wilaya: %s" % byw)
    L += ["",
          "LIMITS",
          "  - Severity is a satellite index (annual p90 composites, 250 m): it is not field-measured severity. Annual p90 composites saturate in dense canopy.",
          "  - Severity (NBR at +1) and the outcome share the recovery process; regression to the mean can create a slope. Outcomes are taken at +2 and later and for two indices.",
          "  - Fires of 2021 and 2022 have only 4 and 3 years of follow-up; recovery at +5 exists only for fires up to 2020.",
          "  - Bootstrap CIs resample patches and ignore spatial clustering and the fact that large fires contribute many correlated patches.",
          "  - Part D uses ESRI classes (modelled) and the stable-forest start of script 24."]
    return L, tabs, fits


def make_figures(joined, esri, fits, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (label, k) in zip(axs[:2], (("NDVI", 3), ("NBR", 3))):
        res = fits.get((label, k))
        if not res:
            continue
        for grp, col in (("other", "#2c6e49"), ("2021", "#c0504d")):
            ys = [res["pred"][(grp, s)] for s in SEV_GRID]
            lo = [res["pci"][(grp, s)][0] for s in SEV_GRID]; hi = [res["pci"][(grp, s)][1] for s in SEV_GRID]
            ax.plot(SEV_GRID, ys, "o-", color=col, label="2021 fires" if grp == "2021" else "other years")
            ax.fill_between(SEV_GRID, lo, hi, color=col, alpha=0.15)
        sv = np.array([r["sev"] for r in joined]); y = np.array([r["aN" if label == "NDVI" else "aB"][IK[k]] for r in joined])
        ax.scatter(sv, y, s=5, color="grey", alpha=0.25)
        ax.axhline(0.9, color="k", lw=0.6, ls=":"); ax.axhline(1, color="k", lw=0.6)
        ax.set_ylim(0.6, 1.1); ax.set_xlabel("Severity (1 - NBR ratio at +1)"); ax.set_ylabel("%s ratio at +%d" % (label, k))
        ax.set_title("%s recovery vs severity" % label, fontsize=9); ax.legend(frameon=False, fontsize=8)
    ax = axs[2]
    if esri:
        esv = np.array([r["sev"] for r in esri if not np.isnan(r["sev"])])
        eq = np.quantile(esv, np.linspace(0, 1, 6))
        xs, ys, lo, hi = [], [], [], []
        for i in range(5):
            sel = [r for r in esri if not np.isnan(r["sev"]) and r["sev"] >= eq[i] and (r["sev"] <= eq[i + 1] if i == 4 else r["sev"] < eq[i + 1])]
            rr = S.excess(sel, 3, "expm")
            if rr:
                xs.append(np.median([r["sev"] for r in sel])); ys.append(rr["excess_pp"]); lo.append(rr["lo"]); hi.append(rr["hi"])
        ys, lo, hi = np.array(ys), np.array(lo), np.array(hi)
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o-", color="#c0504d", capsize=3)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("Severity (quintile medians)"); ax.set_ylabel("Excess non-tree share at +3 (pp)"); ax.set_title("Forest class loss vs severity", fontsize=9)
    f.tight_layout(); f.savefig(os.path.join(outdir, "fig_dose_response.png"), dpi=200); plt.close(f)


# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(13)
    rows_nd, rows_nb = [], []
    for i in range(600):
        year = int(rng.choice([2008, 2012, 2016, 2021, 2021, 2020]))
        sev = float(np.clip(rng.gamma(2.0, 0.12) + (0.15 if year == 2021 else 0), 0, 0.9))
        a1 = 1 - sev
        def traj(first, speed):
            a = np.full(9, np.nan)
            for j, k in enumerate(KS):
                if k <= 0:
                    a[j] = 1.0
                else:
                    a[j] = 1 - (1 - first) * np.exp(-speed * (k - 1)) + rng.normal(0, 0.01)
            return a
        speed = 1.2 - 1.0 * sev
        rows_nb.append({"wilaya": "T", "year": year, "label": i, "n": "n=1", "ncells": int(rng.integers(5, 80)), "elev": 300.0, "a": traj(a1, speed)})
        rows_nd.append({"wilaya": "T", "year": year, "label": i, "n": "n=1", "ncells": rows_nb[-1]["ncells"], "elev": 300.0, "a": traj(1 - 0.4 * sev, speed)})
    joined = join_rows(rows_nd, rows_nb)
    res = fit_predict(joined, "aB", 3)
    b = res["beta"]
    p0, p6 = res["pred"][("other", 0.0)], res["pred"][("other", 0.6)]
    print("predicted ratio at +3: severity 0 -> %.3f, severity 0.6 -> %.3f (expected lower)" % (p0, p6))
    assert p6 < p0 - 0.03, "selftest failed: severity slope"
    dt = dose_table(joined)
    print("dose bins:", len(dt), "first NBR_k3 %.3f, last %.3f" % (dt[0]["NBR_k3"], dt[-1]["NBR_k3"]))
    assert dt[0]["NBR_k3"] > dt[-1]["NBR_k3"], "selftest failed: dose table"
    L, tabs, fits = build_report(joined, [], ["test"])
    print("\n".join(L[:12]))
    print("SELFTEST OK")


# ----------------------------------------------------------------------------
def main():
    wil = ["Skikda", "Jijel", "Annaba", "El Tarf", "Guelma", "Souk Ahras", "Bejaia"]
    for i, a in enumerate(sys.argv):
        if a == "--wilayas" and i + 1 < len(sys.argv):
            wil = [s.strip() for s in sys.argv[i + 1].split(",") if s.strip()]
    os.makedirs(OUT_ROOT, exist_ok=True)
    E.LOGF = open(os.path.join(OUT_ROOT, "run_log_%s.txt" % datetime.datetime.now().strftime("%H%M%S")), "w", encoding="utf-8")
    log("started", datetime.datetime.now().isoformat(timespec="seconds"), "wilayas:", wil)
    if E.gdal is None:
        raise SystemExit("GDAL not found in this Python.")
    R.alias_loader()
    orig_warp = E.warp_window

    def rec_warp(src, gt, proj, x0, y0, w, h, alg, dtype, dst_nodata=None):
        N.LAST["win"] = (x0, y0, w, h)
        return orig_warp(src, gt, proj, x0, y0, w, h, alg, dtype, dst_nodata)
    E.warp_window = rec_warp
    ref = None
    for y in NDVI_YEARS:
        fs = sorted(glob.glob(os.path.join(E.MODIS_ROOT, str(y), "MYD13Q1_A%d*_aligned_12bands.vrt" % y)))
        if fs:
            ref = fs[0]
            break
    ds = E.gdal.Open(ref)
    gt, proj, W, H = ds.GetGeoTransform(), ds.GetProjection(), ds.RasterXSize, ds.RasterYSize
    ds = None
    rows_nd, rows_nb, esri_all, done = [], [], [], []
    for name in wil:
        odir = os.path.join(OUT_ROOT, name.replace(" ", "_"))
        os.makedirs(odir, exist_ok=True)
        try:
            reg = E.prepare_wilaya(name, gt, proj, W, H)
        except Exception as ex:
            log("[%s] FAILED: %s" % (name, ex))
            continue
        done.append(name)
        win = N.LAST.get("win")
        for idx, P, store in (("NDVI", reg["Pn"], rows_nd), ("NBR", reg["Pb"], rows_nb)):
            rows = R.analyse_events(P, NDVI_YEARS, reg["burn"], reg["natural"], reg["cls"], reg["elev"])
            for r in rows:
                r["wilaya"] = name
            store.extend(rows)
            log("[%s] %s patches %d" % (name, idx, len(rows)))
        try:
            ES = N.read_esri(gt, proj, win)
            S.DWV = None
            recs = S.analyse_region(reg["burn"], reg["natural"], reg["cls"], reg["elev"], ES, reg["Pn"], reg["Pb"], NDVI_YEARS, DW=None)
            for r in recs:
                r["wilaya"] = name
            esri_all.extend(recs)
            log("[%s] ESRI stable-forest patches %d" % (name, len(recs)))
        except Exception as ex:
            import traceback
            log("[%s] ESRI part failed: %s\n%s" % (name, ex, traceback.format_exc()))
        jj = join_rows([r for r in rows_nd if r["wilaya"] == name], [r for r in rows_nb if r["wilaya"] == name])
        E.wcsv(os.path.join(odir, "severity_patches.csv"),
               [{"wilaya": name, "fire_year": r["year"], "order": r["n"], "patch": r["label"], "cells": r["ncells"], "severity": round(r["sev"], 4),
                 "elev_m": round(r["elev"], 1), "NDVI_k2": round(float(r["aN"][IK[2]]), 4) if not np.isnan(r["aN"][IK[2]]) else "",
                 "NDVI_k3": round(float(r["aN"][IK[3]]), 4) if not np.isnan(r["aN"][IK[3]]) else "",
                 "NBR_k3": round(float(r["aB"][IK[3]]), 4) if not np.isnan(r["aB"][IK[3]]) else ""} for r in jj])
        del reg
    pdir = os.path.join(OUT_ROOT, "POOLED")
    os.makedirs(pdir, exist_ok=True)
    joined = join_rows(rows_nd, rows_nb)
    if len(joined) < 100:
        log("Too few joined patches (%d); no pooled report." % len(joined))
        return
    L, tabs, fits = build_report(joined, esri_all, done)
    for key, tab in tabs.items():
        if tab:
            E.wcsv(os.path.join(pdir, "table_%s.csv" % key), tab)
    with open(os.path.join(pdir, "SEVERITY_DOSE_RESPONSE_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log("\n" + "\n".join(L))
    try:
        make_figures(joined, esri_all, fits, pdir)
    except Exception as ex:
        log("figures failed:", ex)
    log("Done.")
    E.LOGF.close()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
