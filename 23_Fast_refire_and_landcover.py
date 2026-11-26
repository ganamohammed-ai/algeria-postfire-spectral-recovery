# -*- coding: utf-8 -*-
"""
23_Fast_refire_and_landcover.py
Two analyses for eastern Algeria (MODIS NDVI/NBR, MCD64A1, ESRI 10 m land cover 2017-2025).

PART A  Fast refires.  Cells burned exactly twice (first fire Y1 >= 2006, second fire Y2 <= 2022, no third fire in the
        3 years after Y2).  Outcome = control-adjusted ratio of NDVI / NBR in Y2+k to the PRE-FIRST-FIRE baseline
        (mean of Y1-3..Y1).  Groups by the gap g = Y2 - Y1: 1-2, 3-4, 5-8, 9+ years.  The earlier script (22) excluded
        refires within 5 years; this one studies exactly those.
PART B  Land-cover change after fire.  Fires of 2018-2022; ESRI class in the year before the fire (Y-1) and three
        years after (Y+3); 250 m dominant class.  For burned cells the transition is compared with unburned natural
        controls with the same start class (expected transition), so ESRI year-to-year flicker cancels out.
        Classes: T trees, R rangeland, C crops, B built, O other.

Needs 21_East_feasibility.py and 22_Repeated_fire.py in the same folder.
Usage: python 23_Fast_refire_and_landcover.py [--wilayas A,B,...] [--selftest]
"""
import os, sys, glob, datetime, warnings, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rep22", os.path.join(HERE, "22_Repeated_fire.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
E = R.E

OUT_ROOT = r"C:\Users\User25\Desktop\VEGETATION est\Fast_refire_landcover"
ESRI_DIR = r"D:\DATA ALG_CLIP\LC\ESRI_LULC_10M_NORD_ALGERIE"
ESRI_YEARS = list(range(2017, 2026))
KS, PRE, THR = E.KS, E.PRE, E.THR
FIRE_YEARS, NDVI_YEARS = E.FIRE_YEARS, E.NDVI_YEARS
NBOOT = 600
GAP_GROUPS = [("g=1-2", 1, 2), ("g=3-4", 3, 4), ("g=5-8", 5, 8), ("g=9+", 9, 99)]
CLASSES = ["T", "R", "C", "B", "O"]
LUT = np.zeros(256, np.uint8)            # ESRI code -> 0 invalid, 1 T, 2 R, 3 C, 4 B, 5 O
LUT[2] = 1; LUT[11] = 2; LUT[5] = 3; LUT[7] = 4
for _c in (1, 4, 8, 9):
    LUT[_c] = 5
LC_FIRE_YEARS = list(range(2018, 2023))
LAST = {}


def log(*a):
    E.log(*a)


# ----------------------------------------------------------------------------
# PART A
# ----------------------------------------------------------------------------
def elev_terciles(elev, natural):
    h, w = natural.shape
    e = elev[natural & ~np.isnan(elev)]
    if e.size < 50:
        return np.zeros((h, w), int)
    eq = np.quantile(e, [1 / 3, 2 / 3])
    return np.digitize(np.nan_to_num(elev, nan=float(np.median(e))), eq)


def group_of(g):
    for name, lo, hi in GAP_GROUPS:
        if lo <= g <= hi:
            return name
    return None


def fast_pairs(P, years, burn, natural, cls, elev):
    from scipy import ndimage
    h, w = natural.shape
    fy = FIRE_YEARS
    bstack = np.stack([burn[y] for y in fy])
    elev_t = elev_terciles(elev, natural)
    s33 = np.ones((3, 3), bool)
    rows = []
    count_before = np.zeros((h, w), int)
    last_fire = np.zeros((h, w), int)
    for yi, Y2 in enumerate(fy):
        b = burn[Y2] & natural & (count_before == 1)
        if b.any() and Y2 + 3 <= years[-1]:
            future = np.zeros((h, w), bool)
            for g in range(1, 4):
                if yi + g < len(fy):
                    future |= bstack[yi + g]
            cohort_all = b & ~future
            if cohort_all.any():
                cum_any = np.zeros((h, w), bool)
                for y in fy:
                    if y <= Y2 + 3:
                        cum_any |= burn[y]
                ctrl = natural & ~E._dilate(cum_any, 2)
                lab, _ = ndimage.label(burn[Y2], structure=s33)
                for Y1 in np.unique(last_fire[cohort_all]):
                    if Y1 <= 0 or Y1 - PRE < years[0]:
                        continue
                    grp = group_of(int(Y2 - Y1))
                    if grp is None:
                        continue
                    cohort = cohort_all & (last_fire == Y1)
                    if cohort.sum() < E.MIN_CELLS_PER_PATCH:
                        continue
                    base1 = E.mean_of_years(P, years, int(Y1) - PRE, int(Y1), PRE)
                    coords, a = E.adj_ratios(P, years, Y2, cohort, ctrl, base1, cls, elev_t)
                    if coords is None:
                        continue
                    nxt = np.full(len(coords), 99)
                    for ci, (r, c) in enumerate(coords):
                        col = bstack[yi + 1:, r, c]
                        if col.any():
                            nxt[ci] = int(np.argmax(col)) + 1
                    for j, k in enumerate(KS):
                        if k > 0:
                            a[nxt < k, j] = np.nan
                    labs = lab[coords[:, 0], coords[:, 1]]
                    for (l, n, m) in E.patch_means(labs, a):
                        sel = labs == l
                        rows.append({"year2": Y2, "year1": int(Y1), "gap": int(Y2 - Y1), "grp": grp, "label": int(l), "ncells": n, "a": m,
                                     "elev": float(np.nanmean(elev[coords[sel][:, 0], coords[sel][:, 1]]))})
        count_before += burn[Y2].astype(int)
        last_fire[burn[Y2]] = Y2
    return rows


def report_A(allA, wil):
    ik = {k: KS.index(k) for k in KS}
    L = ["PART A - FAST REFIRES (ratio to the pre-first-fire baseline, k counted from the SECOND fire)", ""]
    tabs, fig = {}, {}
    for idx in ("NDVI", "NBR"):
        rows = allA[idx]
        L.append(idx)
        L.append("  patches by gap group: %s" % {g: sum(1 for r in rows if r["grp"] == g) for g, _, _ in GAP_GROUPS})
        tab = []
        for g, _, _ in GAP_GROUPS:
            M = np.array([r["a"] for r in rows if r["grp"] == g])
            if len(M) < 5:
                L.append("  %s: too few patches (%d)" % (g, len(M)))
                continue
            st = E.stats_from_M(M)
            ci = E.bootstrap(M, nboot=NBOOT)
            L.append("  %s (n=%d): median ratio to original baseline k=+1 %.3f, +2 %.3f, +3 %.3f | below 0.90 at +3: %d (%.0f%%), below 0.80: %d (%.0f%%) | KM recovery +3 %.0f%%, +5 %.0f%%"
                     % (g, len(M), st["med_1"], st["med_2"], st["med_3"], st["n_below90_k3"], 100 * st["below90_k3"],
                        st["n_below80_k3"], 100 * st["below80_k3"], 100 * st["km_3"], 100 * st["km_5"]))
            for k in KS:
                lo, hi = ci.get("med_%d" % k, (np.nan, np.nan))
                tab.append({"index": idx, "group": g, "k": k, "n_patches": st["n_%d" % k], "median": round(st["med_%d" % k], 4),
                            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
            fig[(idx, g)] = (st, ci, M)
        ref = np.array([r["a"] for r in rows if r["grp"] == "g=5-8"])
        for g in ("g=1-2", "g=3-4", "g=9+"):
            Mg = np.array([r["a"] for r in rows if r["grp"] == g])
            if len(ref) >= 5 and len(Mg) >= 5:
                for k in (1, 2, 3):
                    d, lo, hi = R.diff_ci(ref[:, ik[k]], Mg[:, ik[k]])
                    flag = "  <-- CI excludes 0" if (not np.isnan(lo)) and (lo > 0 or hi < 0) else ""
                    L.append("  difference %s - g=5-8 at k=+%d: %+.3f (95%% CI %+.3f to %+.3f)%s" % (g, k, d, lo, hi, flag))
        tabs["A_" + idx] = tab
        # regression on gap (continuous) + elevation
        X = np.array([[1.0, r["gap"], (r["elev"] - 300.0) / 100.0 if not np.isnan(r["elev"]) else np.nan] for r in rows], float)
        y = np.array([r["a"][ik[3]] for r in rows], float)
        res = R.ols_boot(X, y)
        if res is not None:
            beta, lo, hi, n = res
            L.append("  Regression ratio at k=+3 on gap (years), elevation (n=%d): gap %+.4f per year (%+.4f to %+.4f); elevation %+.4f per 100 m"
                     % (n, beta[1], lo[1], hi[1], beta[2]))
        L.append("")
    n12 = sum(1 for r in allA["NBR"] if r["grp"] == "g=1-2")
    n34 = sum(1 for r in allA["NBR"] if r["grp"] == "g=3-4")
    L.append("Heuristic criteria set beforehand: >=30 patches with gap 1-4 (g=1-2 plus g=3-4): %s (%d)" % ("YES" if n12 + n34 >= 30 else "NO", n12 + n34))
    L.append("")
    return L, tabs, fig


# ----------------------------------------------------------------------------
# PART B
# ----------------------------------------------------------------------------
def read_esri(gt, proj, win):
    x0, y0, w, h = win
    ES = {}
    for y in ESRI_YEARS:
        fp = os.path.join(ESRI_DIR, "Esri_LULC_10m_%d_Nord_Algerie.tif" % y)
        if not os.path.exists(fp):
            log("  ESRI missing", y)
            continue
        try:
            src = E.open_no_ovr(fp)
            a = E.warp_window(src, gt, proj, x0, y0, w, h, "mode", E.gdal.GDT_Byte, dst_nodata=0)
            src = None
            ES[y] = LUT[a]
        except Exception as ex:
            log("  ESRI failed", y, ex)
    return ES


def ctrl_matrix(S, Eend, ctrl):
    ok = ctrl & (S > 0) & (Eend > 0)
    C = np.zeros((6, 6))
    if ok.any():
        idx = (S[ok].astype(int) * 6 + Eend[ok].astype(int))
        C = np.bincount(idx, minlength=36).reshape(6, 6).astype(float)
    return C


def lc_transitions(burn, natural, ES, nodata_ok=True):
    """Returns list of patches: dict(year, label, n_from[5], obs[5,5], exp[5,5])."""
    from scipy import ndimage
    fy = FIRE_YEARS
    bstack = np.stack([burn[y] for y in fy])
    s33 = np.ones((3, 3), bool)
    out = []
    # first pass: control matrices per year, and pooled
    ctrls, pooled = {}, np.zeros((6, 6))
    info = {}
    for Y in LC_FIRE_YEARS:
        if (Y - 1) not in ES or (Y + 3) not in ES:
            continue
        yi = fy.index(Y)
        cum_any = np.zeros(natural.shape, bool)
        for y in fy:
            if y <= Y + 3:
                cum_any |= burn[y]
        future = np.zeros(natural.shape, bool)
        for g in range(1, 4):
            future |= bstack[yi + g]
        ctrl = natural & ~E._dilate(cum_any, 2)
        C = ctrl_matrix(ES[Y - 1], ES[Y + 3], ctrl)
        ctrls[Y] = C
        pooled += C
        info[Y] = future
    for Y, C in ctrls.items():
        Pm = np.zeros((6, 6))
        for s in range(1, 6):
            row = C[s, 1:] if C[s, 1:].sum() >= 100 else pooled[s, 1:]
            Pm[s, 1:] = row / max(row.sum(), 1)
        S, Eend = ES[Y - 1], ES[Y + 3]
        cohort = burn[Y] & natural & ~info[Y] & (S > 0) & (Eend > 0)
        if not cohort.any():
            continue
        lab, _ = ndimage.label(burn[Y], structure=s33)
        rr, cc = np.nonzero(cohort)
        labs = lab[rr, cc]
        s_, e_ = S[rr, cc].astype(int), Eend[rr, cc].astype(int)
        for l in np.unique(labs):
            sel = labs == l
            obs = np.zeros((5, 5))
            np.add.at(obs, (s_[sel] - 1, e_[sel] - 1), 1)
            exp = np.zeros((5, 5))
            for s in range(5):
                exp[s] = obs[s].sum() * Pm[s + 1, 1:]
            out.append({"year": Y, "label": int(l), "n": int(sel.sum()), "obs": obs, "exp": exp})
    return out


def lc_summary(patches, nboot=NBOOT, seed=7):
    rng = np.random.default_rng(seed)
    O = np.array([p["obs"] for p in patches])
    X = np.array([p["exp"] for p in patches])
    rows = []

    def rates(idx):
        o, x = O[idx].sum(0), X[idx].sum(0)
        return o, x
    base_o, base_x = rates(np.arange(len(O)))
    boots = []
    for _ in range(nboot):
        i = rng.integers(0, len(O), len(O))
        o, x = rates(i)
        boots.append(((o / np.maximum(o.sum(1, keepdims=True), 1)) - (x / np.maximum(x.sum(1, keepdims=True), 1))))
    boots = np.array(boots)
    for si, sname in enumerate(CLASSES[:2]):
        n_from = base_o[si].sum()
        if n_from < 30:
            continue
        for ei, ename in enumerate(CLASSES):
            ob = base_o[si, ei] / n_from
            ex = base_x[si, ei] / max(base_x[si].sum(), 1)
            lo, hi = np.percentile(boots[:, si, ei], [2.5, 97.5])
            rows.append({"from": sname, "to": ename, "cells_from": int(n_from), "burned_pct": round(100 * ob, 2), "control_pct": round(100 * ex, 2),
                         "excess_pp": round(100 * (ob - ex), 2), "ci_lo_pp": round(100 * lo, 2), "ci_hi_pp": round(100 * hi, 2)})
    return rows


def report_B(lc_rows, npatch, wil):
    L = ["PART B - LAND-COVER CHANGE AFTER FIRE (ESRI 250 m dominant class, year before fire -> 3 years after; fires 2018-2022)", ""]
    L.append("  fire patches used: %d" % npatch)
    for fr in ("T", "R"):
        sub = [r for r in lc_rows if r["from"] == fr]
        if not sub:
            continue
        L.append("  starting as %s (%d burned cells):" % (fr, sub[0]["cells_from"]))
        for r in sub:
            flag = "  <-- CI excludes 0" if (r["ci_lo_pp"] > 0 or r["ci_hi_pp"] < 0) else ""
            L.append("     -> %s: burned %.1f%%, expected from unburned controls %.1f%%, excess %+.1f pp (95%% CI %+.1f to %+.1f)%s"
                     % (r["to"], r["burned_pct"], r["control_pct"], r["excess_pp"], r["ci_lo_pp"], r["ci_hi_pp"], flag))
    L.append("")
    return L


# ----------------------------------------------------------------------------
def make_figures(figA, lc_rows, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"g=1-2": "#c0504d", "g=3-4": "#e08e0b", "g=5-8": "#2c6e49", "g=9+": "#3b6fb6"}
    f, axs = plt.subplots(1, 2, figsize=(11, 4), squeeze=False)
    for ax, idx in zip(axs[0], ("NDVI", "NBR")):
        for g, _, _ in GAP_GROUPS:
            if (idx, g) not in figA:
                continue
            st, ci, M = figA[(idx, g)]
            ax.plot(KS, [st["med_%d" % k] for k in KS], "o-", color=cols[g], label="%s (n=%d)" % (g, len(M)))
            ax.fill_between(KS, [ci["med_%d" % k][0] for k in KS], [ci["med_%d" % k][1] for k in KS], color=cols[g], alpha=0.12)
        ax.axhline(1, color="k", lw=0.6); ax.axhline(THR, color="k", lw=0.6, ls=":"); ax.axvline(0.5, color="k", lw=0.6, ls=":")
        ax.set_title("%s: ratio to original baseline, by gap between fires" % idx, fontsize=9)
        ax.set_xlabel("Years from second fire"); ax.set_ylabel("Ratio to pre-first-fire baseline"); ax.legend(frameon=False, fontsize=8)
    f.tight_layout(); f.savefig(os.path.join(outdir, "fig_fast_refire.png"), dpi=200); plt.close(f)
    if lc_rows:
        f, axs = plt.subplots(1, 2, figsize=(10, 3.8), squeeze=False)
        for ax, fr in zip(axs[0], ("T", "R")):
            sub = [r for r in lc_rows if r["from"] == fr]
            if not sub:
                continue
            x = np.arange(len(sub))
            ex = np.array([r["excess_pp"] for r in sub])
            lo = np.array([r["ci_lo_pp"] for r in sub]); hi = np.array([r["ci_hi_pp"] for r in sub])
            ax.bar(x, ex, color="#c0504d", yerr=[ex - lo, hi - ex], capsize=3)
            ax.set_xticks(x); ax.set_xticklabels(["to " + r["to"] for r in sub])
            ax.axhline(0, color="k", lw=0.6)
            ax.set_ylabel("Excess over unburned controls (pp)"); ax.set_title("Cells starting as %s" % fr, fontsize=9)
        f.tight_layout(); f.savefig(os.path.join(outdir, "fig_landcover_excess.png"), dpi=200); plt.close(f)


# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(11)
    years = list(range(2003, 2026))
    h = w = 160
    base0 = rng.uniform(0.5, 0.8, (h, w))
    P = np.stack([base0 * (1 + rng.normal(0, 0.02, (h, w))) for _ in years]).astype("float32")
    burn = {y: np.zeros((h, w), bool) for y in FIRE_YEARS}
    natural = np.ones((h, w), bool)
    cls = (rng.random((h, w)) < 0.5).astype(int)
    elev = rng.uniform(0, 600, (h, w)).astype("float32")
    k = 0
    for gap, loss in ((2, 0.35), (6, 0.08)):
        for i in range(25):
            r = 4 + (k // 8) * 12
            c = 4 + (k % 8) * 18 if k < 50 else 4
            k += 1
            burn[2008][r:r + 6, c:c + 6] = True
            Y2 = 2008 + gap
            burn[Y2][r:r + 6, c:c + 6] = True
            for t, y in enumerate(years):
                if y >= Y2:
                    P[t, r:r + 6, c:c + 6] *= 1 - loss * np.exp(-0.3 * (y - Y2))   # lasting loss when the gap is short
    rows = fast_pairs(P, years, burn, natural, cls, elev)
    g12 = [r for r in rows if r["grp"] == "g=1-2"]
    g58 = [r for r in rows if r["grp"] == "g=5-8"]
    print("patches: g=1-2 %d, g=5-8 %d" % (len(g12), len(g58)))
    m1 = np.nanmedian([r["a"][KS.index(2)] for r in g12])
    m2 = np.nanmedian([r["a"][KS.index(2)] for r in g58])
    print("median ratio at k=+2: gap 2 -> %.3f, gap 6 -> %.3f" % (m1, m2))
    assert len(g12) >= 15 and len(g58) >= 15 and m1 < m2 - 0.05, "part A selftest failed"
    allA = {"NDVI": [dict(r) for r in rows], "NBR": [dict(r) for r in rows]}
    L, tabs, fig = report_A(allA, ["test"])
    print("\n".join(L[:6]))
    # part B
    ES = {}
    for y in range(2017, 2026):
        a = np.ones((h, w), np.uint8)               # all trees
        flick = rng.random((h, w)) < 0.05
        a[flick] = 2                                # 5% flicker to rangeland
        ES[y] = a
    burn2 = {y: np.zeros((h, w), bool) for y in FIRE_YEARS}
    burn2[2019][20:60, 20:60] = True
    for y in range(2020, 2026):
        ES[y][20:60, 20:60][rng.random((40, 40)) < 0.4] = 3     # 40% of burned cells become crops after the fire
    pat = lc_transitions(burn2, np.ones((h, w), bool), ES)
    rows_b = lc_summary(pat)
    cr = [r for r in rows_b if r["from"] == "T" and r["to"] == "C"][0]
    print("excess T->C: %+.1f pp (expected about +40)" % cr["excess_pp"])
    assert 30 < cr["excess_pp"] < 50, "part B selftest failed"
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
        LAST["win"] = (x0, y0, w, h)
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
    allA = {"NDVI": [], "NBR": []}
    patches_lc, done = [], []
    for name in wil:
        odir = os.path.join(OUT_ROOT, name.replace(" ", "_"))
        os.makedirs(odir, exist_ok=True)
        try:
            reg = E.prepare_wilaya(name, gt, proj, W, H)
        except Exception as ex:
            log("[%s] FAILED: %s" % (name, ex))
            continue
        done.append(name)
        win = LAST.get("win")
        for idx, Pm in (("NDVI", reg["Pn"]), ("NBR", reg["Pb"])):
            rows = fast_pairs(Pm, NDVI_YEARS, reg["burn"], reg["natural"], reg["cls"], reg["elev"])
            for r in rows:
                r["wilaya"], r["index"] = name, idx
            allA[idx].extend(rows)
            log("[%s] %s fast-refire patches by gap group: %s" % (name, idx, {g: sum(1 for r in rows if r["grp"] == g) for g, _, _ in GAP_GROUPS}))
            out = []
            for r in rows:
                d = {"wilaya": name, "index": idx, "year1": r["year1"], "year2": r["year2"], "gap": r["gap"], "group": r["grp"], "patch": r["label"],
                     "cohort_cells": r["ncells"], "elev_m": round(r["elev"], 1)}
                for j, k in enumerate(KS):
                    d["a_k%+d" % k] = "" if np.isnan(r["a"][j]) else round(float(r["a"][j]), 4)
                out.append(d)
            E.wcsv(os.path.join(odir, "fast_refire_%s.csv" % idx), out)
        # land cover
        try:
            ES = read_esri(gt, proj, win)
            pats = lc_transitions(reg["burn"], reg["natural"], ES)
            log("[%s] land-cover: %d fire patches (2018-2022)" % (name, len(pats)))
            for p in pats:
                p["wilaya"] = name
            patches_lc.extend(pats)
            E.wcsv(os.path.join(odir, "landcover_patches.csv"),
                   [{"wilaya": name, "year": p["year"], "patch": p["label"], "cells": p["n"],
                     **{"obs_%s_to_%s" % (CLASSES[s], CLASSES[e]): int(p["obs"][s, e]) for s in range(5) for e in range(5)},
                     **{"exp_%s_to_%s" % (CLASSES[s], CLASSES[e]): round(float(p["exp"][s, e]), 2) for s in range(5) for e in range(5)}}
                    for p in pats])
        except Exception as ex:
            log("[%s] land-cover part failed: %s" % (name, ex))
        del reg
    pdir = os.path.join(OUT_ROOT, "POOLED")
    os.makedirs(pdir, exist_ok=True)
    L = ["FAST REFIRE + LAND COVER REPORT (%s)  wilayas: %s" % (datetime.date.today(), ", ".join(done)), ""]
    figA = {}
    if len(allA["NBR"]) >= 10 and len(allA["NDVI"]) >= 10:
        LA, tabs, figA = report_A(allA, done)
        L += LA
        for key, tab in tabs.items():
            E.wcsv(os.path.join(pdir, "table_%s.csv" % key), tab)
    else:
        L.append("PART A: too few usable patches.")
        L.append("")
    lc_rows = []
    if len(patches_lc) >= 10:
        lc_rows = lc_summary(patches_lc)
        L += report_B(lc_rows, len(patches_lc), done)
        E.wcsv(os.path.join(pdir, "table_landcover_excess.csv"), lc_rows)
    else:
        L.append("PART B: too few fire patches with land-cover transitions.")
        L.append("")
    L += ["LIMITS",
          "  - Part A: only cells burned exactly twice (fires before 2001 unknown), without a third fire within 3 years of the second.",
          "  - Part B: ESRI 10 m classes are modelled and flicker between trees and rangeland; the comparison with unburned controls removes the average flicker but not systematic fire-related misclassification (burned trees can be labelled rangeland or bare for some time).",
          "  - Part B covers fires 2018-2022 only (ESRI starts in 2017; three years of follow-up needed); 250 m dominant class hides small conversions.",
          "  - MCD64A1: June-October, 500 m. Bootstrap CIs resample patches and ignore spatial clustering."]
    with open(os.path.join(pdir, "FAST_REFIRE_LANDCOVER_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log("\n" + "\n".join(L))
    try:
        make_figures(figA, lc_rows, pdir)
    except Exception as ex:
        log("figures failed:", ex)
    log("Done.")
    E.LOGF.close()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
