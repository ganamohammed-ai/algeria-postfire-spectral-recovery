# -*- coding: utf-8 -*-
"""
24_Forest_to_shrub_robustness.py
Robustness of the finding "burned forest turns into rangeland/shrub in ESRI classes" (script 23, part B).

Design
  * Start cells: ESRI class TREES in BOTH Y-1 and Y-2 (stable forest), fires of 2019-2022, natural cover (WorldCover mask).
  * Outcome: ESRI class != trees at Y+h (h = 1..5, where available), 250 m dominant class.
  * Controls: natural stable-forest cells NEVER burned 2001-2025 and not within 2 cells of a burn, matched on
    cover class x elevation tercile x pre-fire NDVI tercile (mean of Y-3..Y-1).  The simple expectation (start class only,
    as in script 23) is also reported, to show how much matching changes the answer.
  * Persistence: balanced panel (fires of 2019-2020 only) followed to h = 1..5.
  * Severity: patch mean of (1 - control-adjusted NBR ratio at k=+1), terciles.
  * Independent check: Dynamic World 2025 (if its band holds labels 0-8): share of non-tree cells in 2025.

Needs 21_*, 22_*, 23_* in the same folder.
Usage: python 24_Forest_to_shrub_robustness.py [--wilayas A,B,...] [--selftest]
"""
import os, sys, glob, datetime, warnings, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fast23", os.path.join(HERE, "23_Fast_refire_and_landcover.py"))
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)
R, E = N.R, N.E

OUT_ROOT = r"C:\Users\User25\Desktop\VEGETATION est\Forest_to_shrub"
DW_PATH = r"D:\DATA ALG_CLIP\DW 2025\2025 DW.tif"
KS, FIRE_YEARS, NDVI_YEARS = E.KS, E.FIRE_YEARS, E.NDVI_YEARS
FY_RANGE = [2019, 2020, 2021, 2022]
HMAX = 5
NBOOT = 600
MIN_CTRL_STRATUM = 20


def log(*a):
    E.log(*a)


# ----------------------------------------------------------------------------
def analyse_region(burn, natural, cls, elev, ES, Pn, Pb, years, DW=None):
    from scipy import ndimage
    h, w = natural.shape
    fy = FIRE_YEARS
    elev_t = N.elev_terciles(elev, natural)
    s33 = np.ones((3, 3), bool)
    cum_all = np.zeros((h, w), bool)
    for y in fy:
        cum_all |= burn[y]
    ctrl_never = natural & ~E._dilate(cum_all, 2)
    out = []
    for Y in FY_RANGE:
        if (Y - 1) not in ES or (Y - 2) not in ES:
            continue
        start = natural & (ES[Y - 1] == 1) & (ES[Y - 2] == 1)
        ctrl = ctrl_never & start
        base = E.mean_of_years(Pn, years, Y - 3, Y - 1, 3)
        strata = R.strata_from(ctrl, base, cls, elev_t)
        if strata is None:
            continue
        yi = fy.index(Y)
        burned = burn[Y] & start & ~np.isnan(base) & (base > 0.05)
        if burned.sum() < E.MIN_CELLS_PER_PATCH:
            continue
        lab, _ = ndimage.label(burn[Y], structure=s33)
        # severity from NBR k=+1 (control-adjusted)
        near = E._dilate(cum_all, 2)
        ctrl_b = natural & ~near
        base_b = E.mean_of_years(Pb, years, Y - 3, Y, 3)
        coords, a = E.adj_ratios(Pb, years, Y, burned, ctrl_b, base_b, cls, elev_t)
        sev_cell = {}
        if coords is not None:
            v = 1.0 - a[:, KS.index(1)]
            for (r, c), s in zip(coords, v):
                sev_cell[(r, c)] = s
        rec = {}
        for hh in range(1, HMAX + 1):
            if Y + hh > 2025 or (Y + hh) not in ES:
                continue
            future = np.zeros((h, w), bool)
            for g in range(1, hh + 1):
                future |= burn[fy[yi + g]]
            end = ES[Y + hh]
            okc = ctrl & (end > 0)
            nonT_c = (end != 1)
            sums = np.bincount(strata[okc], weights=nonT_c[okc].astype(float), minlength=18)
            cnts = np.bincount(strata[okc], minlength=18)
            p_s = np.where(cnts >= MIN_CTRL_STRATUM, sums / np.maximum(cnts, 1), np.nan)
            p_simple = float(nonT_c[okc].mean()) if okc.sum() > 0 else np.nan
            cohort = burned & ~future & (end > 0)
            rr, cc = np.nonzero(cohort)
            if len(rr) == 0:
                continue
            pm = p_s[strata[rr, cc]]
            keep = ~np.isnan(pm)
            rr, cc, pm = rr[keep], cc[keep], pm[keep]
            labs = lab[rr, cc]
            nt = nonT_c[rr, cc].astype(float)
            for l in np.unique(labs):
                sel = labs == l
                d = rec.setdefault(int(l), {"n": np.zeros(HMAX + 1), "obs": np.zeros(HMAX + 1), "expm": np.zeros(HMAX + 1), "exps": np.zeros(HMAX + 1)})
                d["n"][hh] = sel.sum()
                d["obs"][hh] = nt[sel].sum()
                d["expm"][hh] = pm[sel].sum()
                d["exps"][hh] = p_simple * sel.sum()
        # independent check: DW
        dwrec = {}
        if DW is not None:
            future_all = np.zeros((h, w), bool)
            for g in range(1, 2025 - Y + 1):
                future_all |= burn[fy[yi + g]]
            okc = ctrl & (DW >= 0) & (DW <= 8) & (DWV)
            nonT_c = (DW != 1)
            sums = np.bincount(strata[okc], weights=nonT_c[okc].astype(float), minlength=18)
            cnts = np.bincount(strata[okc], minlength=18)
            p_s = np.where(cnts >= MIN_CTRL_STRATUM, sums / np.maximum(cnts, 1), np.nan)
            cohort = burned & ~future_all & DWV
            rr, cc = np.nonzero(cohort)
            pm = p_s[strata[rr, cc]]
            keep = ~np.isnan(pm)
            rr, cc, pm = rr[keep], cc[keep], pm[keep]
            labs = lab[rr, cc]
            nt = nonT_c[rr, cc].astype(float)
            for l in np.unique(labs):
                sel = labs == l
                dwrec[int(l)] = (int(sel.sum()), float(nt[sel].sum()), float(pm[sel].sum()))
        for l, d in rec.items():
            sel = lab == l
            ys, xs = np.nonzero(sel & burned)
            sv = [sev_cell[(r, c)] for r, c in zip(ys, xs) if (r, c) in sev_cell and not np.isnan(sev_cell[(r, c)])]
            out.append({"year": Y, "label": l, "sev": float(np.mean(sv)) if sv else np.nan,
                        "elev": float(np.nanmean(elev[ys, xs])) if len(ys) else np.nan, "n": d["n"], "obs": d["obs"],
                        "expm": d["expm"], "exps": d["exps"], "dw": dwrec.get(l)})
    return out


DWV = None   # set per region (valid mask for Dynamic World labels)


# ----------------------------------------------------------------------------
def excess(recs, h, kind="expm", nboot=NBOOT, seed=5):
    sel = [r for r in recs if r["n"][h] > 0]
    if len(sel) < 5:
        return None
    n = np.array([r["n"][h] for r in sel]); o = np.array([r["obs"][h] for r in sel]); x = np.array([r[kind][h] for r in sel])
    est = (o.sum() - x.sum()) / n.sum()
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(sel), len(sel))
        bs.append((o[i].sum() - x[i].sum()) / n[i].sum())
    return {"n_patches": len(sel), "n_cells": int(n.sum()), "obs_pct": 100 * o.sum() / n.sum(), "exp_pct": 100 * x.sum() / n.sum(),
            "excess_pp": 100 * est, "lo": 100 * np.percentile(bs, 2.5), "hi": 100 * np.percentile(bs, 97.5)}


def excess_dw(recs, nboot=NBOOT, seed=6, years=None):
    sel = [r for r in recs if r["dw"] is not None and r["dw"][0] > 0 and (years is None or r["year"] in years)]
    if len(sel) < 5:
        return None
    n = np.array([r["dw"][0] for r in sel], float); o = np.array([r["dw"][1] for r in sel]); x = np.array([r["dw"][2] for r in sel])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(sel), len(sel))
        bs.append((o[i].sum() - x[i].sum()) / n[i].sum())
    return {"n_patches": len(sel), "n_cells": int(n.sum()), "obs_pct": 100 * o.sum() / n.sum(), "exp_pct": 100 * x.sum() / n.sum(),
            "excess_pp": 100 * (o.sum() - x.sum()) / n.sum(), "lo": 100 * np.percentile(bs, 2.5), "hi": 100 * np.percentile(bs, 97.5)}


def fmt(r):
    if r is None:
        return "too few patches"
    flag = "  <-- CI excludes 0" if (r["lo"] > 0 or r["hi"] < 0) else ""
    return "patches %d, cells %d | burned non-tree %.1f%%, expected %.1f%%, excess %+.1f pp (95%% CI %+.1f to %+.1f)%s" % (
        r["n_patches"], r["n_cells"], r["obs_pct"], r["exp_pct"], r["excess_pp"], r["lo"], r["hi"], flag)


def build_report(recs, wil, dw_used):
    L = ["FOREST -> SHRUB ROBUSTNESS REPORT (%s)  wilayas: %s" % (datetime.date.today(), ", ".join(wil)), ""]
    L.append("Stable-forest start (ESRI trees in Y-1 and Y-2), fires 2019-2022, patches: %d" % len(recs))
    L.append("")
    tab = []
    L.append("1. Excess non-tree share vs time since fire (all fires with that horizon available)")
    for h in range(1, HMAX + 1):
        rm, rs = excess(recs, h, "expm"), excess(recs, h, "exps")
        L.append("  h=+%d  matched controls: %s" % (h, fmt(rm)))
        if rs is not None:
            L.append("        simple (start class only): excess %+.1f pp (%+.1f to %+.1f)" % (rs["excess_pp"], rs["lo"], rs["hi"]))
        for kind, r in (("matched", rm), ("simple", rs)):
            if r:
                tab.append({"panel": "all", "horizon": h, "controls": kind, **{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}})
    L.append("")
    L.append("2. Persistence, balanced panel (fires of 2019-2020 only, followed to +5)")
    bal = [r for r in recs if r["year"] in (2019, 2020)]
    for h in range(1, HMAX + 1):
        r = excess(bal, h, "expm")
        L.append("  h=+%d  %s" % (h, fmt(r)))
        if r:
            tab.append({"panel": "balanced_2019_2020", "horizon": h, "controls": "matched", **{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}})
    L.append("")
    L.append("3. By fire cohort, horizon +3 (matched)")
    for Y in FY_RANGE:
        r = excess([x for x in recs if x["year"] == Y], 3, "expm")
        L.append("  fires of %d: %s" % (Y, fmt(r)))
    L.append("")
    L.append("4. By fire severity (patch mean of 1 - NBR ratio at +1), horizon +3 (matched)")
    sv = [r for r in recs if r["n"][3] > 0 and not np.isnan(r["sev"])]
    if len(sv) >= 30:
        q = np.quantile([r["sev"] for r in sv], [1 / 3, 2 / 3])
        for nm, lo, hi in (("low", -9, q[0]), ("medium", q[0], q[1]), ("high", q[1], 9)):
            sub = [r for r in sv if lo < r["sev"] <= hi] if nm != "low" else [r for r in sv if r["sev"] <= hi]
            rr = excess(sub, 3, "expm")
            L.append("  %s severity (%.2f to %.2f): %s" % (nm, min(r["sev"] for r in sub) if sub else np.nan, max(r["sev"] for r in sub) if sub else np.nan, fmt(rr)))
            if rr:
                tab.append({"panel": "severity_" + nm, "horizon": 3, "controls": "matched", **{k: round(v, 2) if isinstance(v, float) else v for k, v in rr.items()}})
    else:
        L.append("  too few patches with severity")
    L.append("")
    L.append("5. Independent check, Dynamic World 2025 (non-tree share in 2025; fires 2019-2022 without a later fire)")
    if dw_used:
        r = excess_dw(recs)
        L.append("  all: %s" % fmt(r))
        if r:
            tab.append({"panel": "dynamic_world_2025", "horizon": 0, "controls": "matched", **{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}})
        for Y in FY_RANGE:
            L.append("  fires of %d: %s" % (Y, fmt(excess_dw(recs, years=[Y]))))
    else:
        L.append("  not available (Dynamic World file missing or its band is not a 0-8 label map)")
    L += ["",
          "LIMITS",
          "  - ESRI classes are model outputs: burned canopy can be labelled rangeland or bare for a while without real type change; persistence to +4/+5 and Dynamic World are the checks.",
          "  - Matching removes differences in cover class, elevation and pre-fire NDVI, not unobserved site differences (e.g. stand density, aspect).",
          "  - Cells that burn again are removed per horizon, which selects against the worst-affected cells.",
          "  - Fires 2019-2022 only; MCD64A1 is June-October at 500 m; bootstrap CIs resample patches and ignore spatial clustering."]
    return L, tab


def make_figures(recs, outdir, dw_used):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, axs = plt.subplots(1, 2, figsize=(10.5, 4))
    ax = axs[0]
    for sub, lab_, col, mk in ((recs, "all fires", "#c0504d", "o-"), ([r for r in recs if r["year"] in (2019, 2020)], "balanced panel 2019-2020", "#2c6e49", "s--")):
        xs, ys, lo, hi = [], [], [], []
        for h in range(1, HMAX + 1):
            r = excess(sub, h, "expm")
            if r:
                xs.append(h); ys.append(r["excess_pp"]); lo.append(r["lo"]); hi.append(r["hi"])
        if xs:
            ax.plot(xs, ys, mk, color=col, label=lab_)
            ax.fill_between(xs, lo, hi, color=col, alpha=0.15)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Years after fire"); ax.set_ylabel("Excess non-tree share (pp)"); ax.set_title("Forest cells turning non-tree, matched controls", fontsize=9); ax.legend(frameon=False, fontsize=8)
    ax = axs[1]
    sv = [r for r in recs if r["n"][3] > 0 and not np.isnan(r["sev"])]
    if len(sv) >= 30:
        q = np.quantile([r["sev"] for r in sv], [1 / 3, 2 / 3])
        groups = [("low", [r for r in sv if r["sev"] <= q[0]]), ("medium", [r for r in sv if q[0] < r["sev"] <= q[1]]), ("high", [r for r in sv if r["sev"] > q[1]])]
        vals = [(g, excess(s, 3, "expm")) for g, s in groups]
        vals = [(g, r) for g, r in vals if r]
        x = np.arange(len(vals))
        ex = np.array([r["excess_pp"] for g, r in vals]); lo = np.array([r["lo"] for g, r in vals]); hi = np.array([r["hi"] for g, r in vals])
        ax.bar(x, ex, color="#c0504d", yerr=[ex - lo, hi - ex], capsize=3)
        ax.set_xticks(x); ax.set_xticklabels([g for g, r in vals]); ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("Fire severity (NBR drop)"); ax.set_ylabel("Excess non-tree share at +3 (pp)"); ax.set_title("Effect of severity", fontsize=9)
    f.tight_layout(); f.savefig(os.path.join(outdir, "fig_forest_to_shrub.png"), dpi=200); plt.close(f)


# ----------------------------------------------------------------------------
def selftest():
    global DWV
    rng = np.random.default_rng(21)
    years = list(range(2003, 2026))
    h = w = 160
    base0 = rng.uniform(0.5, 0.8, (h, w))
    Pn = np.stack([base0 * (1 + rng.normal(0, 0.02, (h, w))) for _ in years]).astype("float32")
    Pb = Pn.copy()
    burn = {y: np.zeros((h, w), bool) for y in FIRE_YEARS}
    natural = np.ones((h, w), bool)
    cls = np.zeros((h, w), int)
    elev = rng.uniform(0, 600, (h, w)).astype("float32")
    ES = {}
    for y in range(2017, 2026):
        a = np.ones((h, w), np.uint8)
        a[rng.random((h, w)) < 0.04] = 2
        ES[y] = a
    mask = np.zeros((h, w), bool)
    for i in range(3):
        for j in range(4):
            mask[10 + i * 45:10 + i * 45 + 30, 10 + j * 38:10 + j * 38 + 26] = True
    burn[2020] |= mask
    blk = mask & (rng.random((h, w)) < 0.35)
    for y in range(2021, 2026):
        ES[y][blk] = 2
    DW = np.ones((h, w), np.uint8)
    DW[blk] = 5
    DW[rng.random((h, w)) < 0.04] = 2
    DWV = np.ones((h, w), bool)
    recs = analyse_region(burn, natural, cls, elev, ES, Pn, Pb, years, DW=DW)
    r3 = excess(recs, 3, "expm")
    r5 = excess(recs, 5, "expm")
    d = excess_dw(recs)
    print("excess at +3: %+.1f pp; at +5: %+.1f pp; DW: %+.1f pp (expected about +33)" % (r3["excess_pp"], r5["excess_pp"], d["excess_pp"]))
    assert 25 < r3["excess_pp"] < 40 and 25 < r5["excess_pp"] < 40 and 25 < d["excess_pp"] < 40, "selftest failed"
    L, tab = build_report(recs, ["test"], True)
    print("\n".join(L[:12]))
    print("SELFTEST OK")


# ----------------------------------------------------------------------------
def read_dw(gt, proj, win):
    global DWV
    if not os.path.exists(DW_PATH):
        log("  Dynamic World file not found:", DW_PATH)
        return None
    try:
        ds = E.gdal.Open(DW_PATH)
        nb = ds.RasterCount
        dt = E.gdal.GetDataTypeName(ds.GetRasterBand(1).DataType)
        ds = None
        log("  Dynamic World file: %d band(s), type %s" % (nb, dt))
        if dt not in ("Byte", "UInt16", "Int16", "UInt32", "Int32"):
            log("  Dynamic World band 1 is not an integer label band: skipped")
            return None
        x0, y0, w, h = win
        src = E.open_no_ovr(DW_PATH)
        a = E.warp_window(src, gt, proj, x0, y0, w, h, "mode", E.gdal.GDT_Byte, dst_nodata=255)
        src = None
        vals, cnt = np.unique(a, return_counts=True)
        log("  Dynamic World values in window:", dict(zip(vals.tolist(), cnt.tolist())))
        valid = (a <= 8)
        if valid.mean() < 0.5 or (a[valid] == 1).mean() == 0:
            log("  Dynamic World does not look like a 0-8 label map: skipped")
            return None
        DWV = valid
        return a
    except Exception as ex:
        log("  Dynamic World failed:", ex)
        return None


def main():
    global DWV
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
    allrecs, done, dw_any = [], [], False
    for name in wil:
        odir = os.path.join(OUT_ROOT, name.replace(" ", "_"))
        os.makedirs(odir, exist_ok=True)
        try:
            reg = E.prepare_wilaya(name, gt, proj, W, H)
        except Exception as ex:
            log("[%s] FAILED: %s" % (name, ex))
            continue
        win = N.LAST.get("win")
        try:
            ES = N.read_esri(gt, proj, win)
            DWV = None
            DW = read_dw(gt, proj, win)
            if DW is not None:
                dw_any = True
            recs = analyse_region(reg["burn"], reg["natural"], reg["cls"], reg["elev"], ES, reg["Pn"], reg["Pb"], NDVI_YEARS, DW=DW)
        except Exception as ex:
            import traceback
            log("[%s] analysis failed: %s\n%s" % (name, ex, traceback.format_exc()))
            continue
        done.append(name)
        for r in recs:
            r["wilaya"] = name
        allrecs.extend(recs)
        log("[%s] fire patches with stable-forest cells: %d" % (name, len(recs)))
        rows = []
        for r in recs:
            d = {"wilaya": name, "fire_year": r["year"], "patch": r["label"], "severity": "" if np.isnan(r["sev"]) else round(r["sev"], 4), "elev_m": round(r["elev"], 1)}
            for hh in range(1, HMAX + 1):
                d["n_h%d" % hh] = int(r["n"][hh]); d["obs_nonT_h%d" % hh] = int(r["obs"][hh]); d["exp_matched_h%d" % hh] = round(float(r["expm"][hh]), 2)
            if r["dw"]:
                d["dw_n"], d["dw_obs_nonT"], d["dw_exp"] = r["dw"][0], int(r["dw"][1]), round(r["dw"][2], 2)
            rows.append(d)
        E.wcsv(os.path.join(odir, "forest_patches.csv"), rows)
        del reg
    pdir = os.path.join(OUT_ROOT, "POOLED")
    os.makedirs(pdir, exist_ok=True)
    if len(allrecs) < 10:
        log("Too few usable patches; no pooled report.")
        return
    L, tab = build_report(allrecs, done, dw_any)
    E.wcsv(os.path.join(pdir, "table_forest_to_shrub.csv"), tab)
    with open(os.path.join(pdir, "FOREST_TO_SHRUB_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log("\n" + "\n".join(L))
    try:
        make_figures(allrecs, pdir, dw_any)
    except Exception as ex:
        log("figures failed:", ex)
    log("Done.")
    E.LOGF.close()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
