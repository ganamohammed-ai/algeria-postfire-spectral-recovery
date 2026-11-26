# -*- coding: utf-8 -*-
"""
32b_Forest_shrub_and_prefire_mask.py - heavy tests requested in the review of the manuscript.
 1  re-runs the event-study pipeline of script 26 (configuration B2, seven wilayas, same seeds/rules) with two additions per patch:
      shrub   share of the patch's cells that are shrubland (WorldCover class 20) - the rest is tree cover;
      pre_T / pre_R   share of cells classified Trees / Rangeland in the ESRI map of the year BEFORE the fire (only fires of 2018+).
    Output: Review_tests\\POOLED\\patches_B2x.csv   (the main results are not touched; placebo is skipped)
 2  E  results separately for forest (shrub share < 0.5) and maquis (>= 0.5): medians, share below 0.90, KM recovery, fire-order contrast, dNBR and rain correlations
 3  F  historical-mask check for fires 2018-2022: patches whose cells were predominantly tree/rangeland in the year before the fire
 4  G  Hansen tree cover 2000 (30 m; read from the web with /vsicurl/ or from a local file): (i) how much burned tree cover of 2000 lies OUTSIDE the 2020 natural mask
    (possible survivorship) compared with unburned cells; (ii) recovery by tree-cover-2000 class for fires 2006-2017.  Needs internet or HANSEN_TIF.
Usage: python 32b_Forest_shrub_and_prefire_mask.py [--analyse-only] [--selftest]   (needs 21_* ... 26_*, 32a in the same folder)
"""
import os, sys, csv, importlib.util, datetime, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\Users\User25\Desktop\VEGETATION est"
OUT = os.path.join(ROOT, "Review_tests")
CLIM = os.path.join(ROOT, "Climate_drought_drivers", "POOLED", "patch_climate.csv")
KS = [1, 2, 3, 4, 5]
HANSEN_URL = "/vsicurl/https://storage.googleapis.com/earthenginepartners-hansen/GFC-2023-v1.11/Hansen_GFC-2023-v1.11_treecover2000_40N_000E.tif"
HANSEN_LOCAL = os.environ.get("HANSEN_TIF", "")


def log(*a):
    print(" ".join(str(x) for x in a), flush=True)


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


HANSEN_CODE = """
EXTRA_TC = {}
EXCL = []
def _tc(cc):
    a = EXTRA_TC.get("tc")
    if a is None:
        return np.nan
    return float(np.nanmean(a[cc[:, 0], cc[:, 1]]))

def _load_hansen(name, gt, proj, win, reg):
    EXTRA_TC.clear()
    try:
        x0, y0, w, h = win
        ulx, uly = gt[0] + x0 * gt[1], gt[3] + y0 * gt[5]
        lrx, lry = ulx + w * gt[1], uly + h * gt[5]
        ds = E.gdal.Warp("", HANSEN_SRC, format="MEM", outputBounds=(ulx, lry, lrx, uly), width=w, height=h, dstSRS=proj,
                         resampleAlg="average", outputType=E.gdal.GDT_Float32, srcNodata=255, dstNodata=-1)
        a = ds.GetRasterBand(1).ReadAsArray().astype("float32")
        a[a < 0] = np.nan
        EXTRA_TC["tc"] = a
        inside, natural = reg["inside"], reg["natural"]
        ever = np.zeros(natural.shape, bool)
        for y in FIRE_YEARS:
            if y <= 2020:
                ever |= reg["burn"][y]
        hf = (a >= 30) & inside
        EXCL.append({"wilaya": name, "burned_HF_cells": int((ever & hf).sum()), "burned_HF_in_natural": int((ever & hf & natural).sum()),
                     "unburned_HF_cells": int((~ever & hf).sum()), "unburned_HF_in_natural": int((~ever & hf & natural).sum()),
                     "burned_all_cells": int((ever & inside).sum()), "burned_all_in_natural": int((ever & inside & natural).sum())})
        log("[%s] Hansen tree cover 2000 loaded" % name)
    except Exception as _ex:
        log("[%s] Hansen layer failed (%s) - tree-cover tests will be skipped" % (name, _ex))
"""


def load_26_patched():
    src = open(os.path.join(HERE, "26_Robustness_review.py"), encoding="utf-8").read()
    a1 = '"sevd": np.nan, "sevr": np.nan}'
    a2 = '"sevd": b["sevd"], "sevr": b["sevr"],'
    a3 = '            win = LAST.get("win")'
    for a in (a1, a2, a3):
        if src.count(a) != 1:
            raise SystemExit("script 26 has changed: anchor not found: %s" % a)
    src = src.replace(a1, '"sevd": np.nan, "sevr": np.nan, "shrub": float(np.mean(cls[coords[sel][:, 0], coords[sel][:, 1]] == 1)), '
                          '"pre_T": _pre(Y, coords[sel], 1), "pre_R": _pre(Y, coords[sel], 2), "tc2000": _tc(coords[sel])}')
    src = src.replace(a2, a2 + ' "shrub": r.get("shrub", np.nan), "pre_T": r.get("pre_T", np.nan), "pre_R": r.get("pre_R", np.nan), "tc2000": r.get("tc2000", np.nan),')
    src = src.replace(a3, a3 + '\n            EXTRA_ES.clear()\n            try:\n                EXTRA_ES.update(N.read_esri(gt, proj, win))\n            except Exception as _ex:\n                log("ESRI pre-fire layers failed: %s" % _ex)\n            _load_hansen(name, gt, proj, win, reg)')
    src = src.replace("HERE = os.path.dirname(os.path.abspath(__file__))", "HERE = %r" % HERE, 1)
    src += '''
EXTRA_ES = {}
def _pre(Y, cc, code):
    es = EXTRA_ES.get(Y - 1)
    if es is None:
        return np.nan
    return float(np.mean(es[cc[:, 0], cc[:, 1]] == code))
'''
    src += HANSEN_CODE.replace('HANSEN_SRC', repr(HANSEN_LOCAL if HANSEN_LOCAL and os.path.exists(HANSEN_LOCAL) else HANSEN_URL))
    mod = type(sys)("rob26x")
    mod.__file__ = os.path.join(HERE, "26_Robustness_review.py")
    exec(compile(src, "26_patched", "exec"), mod.__dict__)
    return mod


def run_pipeline():
    M = load_26_patched()
    M.OUT_ROOT = OUT
    os.makedirs(OUT, exist_ok=True)
    sys.argv = [sys.argv[0], "--no-placebo"]
    try:
        M.main()
    except Exception as ex:
        import traceback
        log("script 26 stopped:", ex, traceback.format_exc())
    pdir = os.path.join(OUT, "POOLED")
    cache = os.path.join(pdir, "cache_rows.pkl")
    if not os.path.exists(cache):
        raise SystemExit("no cache from the pipeline")
    with open(cache, "rb") as fh:
        cfg_rows = pickle.load(fh)[0]
    J = M.join2(cfg_rows[M.MAIN]["NDVI"], cfg_rows[M.MAIN]["NBR"])
    rows = []
    for r in J:
        d = {"wilaya": r["wilaya"], "fire_year": r["year"], "order": r["n"], "patch": r["label"], "cells": r["ncells"], "elev_m": round(r["elev"], 1),
             "severity_old": round(r["sev"], 4), "dNBR": "" if np.isnan(r["sevd"]) else round(r["sevd"], 4), "RdNBR": "" if np.isnan(r["sevr"]) else round(r["sevr"], 4),
             "shrub": round(float(r["shrub"]), 3), "pre_T": "" if np.isnan(r["pre_T"]) else round(float(r["pre_T"]), 3), "pre_R": "" if np.isnan(r["pre_R"]) else round(float(r["pre_R"]), 3),
             "tc2000": "" if np.isnan(r["tc2000"]) else round(float(r["tc2000"]), 1)}
        for pref, key in (("NDVI", "aN"), ("NBR", "aB")):
            for k in M.KS:
                v = r[key][M.IK[k]]
                d["%s_k%+d" % (pref, k)] = "" if np.isnan(v) else round(float(v), 4)
        rows.append(d)
    M.wcsv(os.path.join(pdir, "patches_B2x.csv"), rows)
    if getattr(M, "EXCL", None):
        M.wcsv(os.path.join(OUT, "hansen_exclusion_by_wilaya.csv"), M.EXCL)
    log("patch table written:", len(rows), "patches")
    return os.path.join(pdir, "patches_B2x.csv")


# ---------------------------------------------------------------- analysis
def analyse(csvp, outdir, clim=None, q=None):
    q = q or load_module("q32a", "32a_Review_tests_quick.py")
    rows = q.read_csv(csvp)
    rng = np.random.default_rng(321)
    L = ["FOREST VS MAQUIS AND PRE-FIRE MASK (%s)" % datetime.date.today().isoformat(), "", "patches: %d" % len(rows)]
    shrub = q.col(rows, "shrub")
    cls = np.where(shrub >= 0.5, "maquis", "forest")
    L.append("patches by class (shrub share >= 0.5 = maquis): forest %d, maquis %d; mixed patches (0.2-0.8 shrub): %d" % ((cls == "forest").sum(), (cls == "maquis").sum(), ((shrub > 0.2) & (shrub < 0.8)).sum()))
    L.append("")
    L.append("E. FOREST AND MAQUIS SEPARATELY")
    J = None
    if clim and os.path.exists(clim):
        try:
            m28 = load_module("m28", "28_Climate_drought_drivers.py")
            J = m28.merge_tables(rows, q.read_csv(clim))
        except Exception as ex:
            L.append("   (climate join failed: %s)" % ex)
    from scipy.stats import spearmanr
    for c in ("forest", "maquis"):
        sub = [r for r, k in zip(rows, cls) if k == c]
        cl = q.clu(sub)
        L.append("  %s: %d patches, %d wilaya-year clusters" % (c, len(sub), len(set(cl))))
        for idx in ("NDVI", "NBR"):
            parts = []
            for k in (1, 2, 3, 5):
                v = q.col(sub, "%s_k%+d" % (idx, k)); v = v[~np.isnan(v)]
                parts.append("+%d: %.3f" % (k, np.median(v)) if len(v) else "+%d: n/a" % k)
            v3 = q.col(sub, "%s_k+3" % idx); v3 = v3[~np.isnan(v3)]
            T, E = [], []
            for r in sub:
                sp = q.spell([q.f(r["%s_k%+d" % (idx, k)]) for k in KS], 0.90)
                if sp:
                    T.append(sp[0]); E.append(sp[1])
            kmc = q.km_curve(np.array(T), np.array(E))
            L.append("     %s medians %s | share below 0.90 at +3: %.1f%% | KM recovered by +2/+3/+4: %.0f/%.0f/%.0f%% (dip patches %d)" % (
                idx, " ".join(parts), 100 * np.mean(v3 < 0.9), 100 * kmc[1], 100 * kmc[2], 100 * kmc[3], len(T)))
        o = np.array([r["order"] for r in sub])
        y = q.col(sub, "NBR_k+3")
        for g in ("n=2", "n=3+"):
            d, lo, hi, _, _ = q.boot_diff(y[o == g], cl[o == g], y[o == "n=1"], cl[o == "n=1"], q.med, rng)
            L.append("     NBR +3, fire order %s minus n=1: %+.3f (cluster-bootstrap 95%% CI %+.3f to %+.3f); n=1: %d, %s: %d" % (g, d, lo, hi, (o == "n=1").sum(), g, (o == g).sum()))
        dn = q.col(sub, "dNBR")
        for nm in ("NBR_k+2", "NBR_k+3", "NBR_k+5"):
            yy = q.col(sub, nm); ok = ~np.isnan(dn) & ~np.isnan(yy)
            L.append("     Spearman dNBR vs %s: %+.2f (n=%d)" % (nm, spearmanr(dn[ok], yy[ok])[0] if ok.sum() > 10 else np.nan, ok.sum()))
        if J is not None:
            Jc = [r for r, k in zip(J, cls) if k == c] if len(J) == len(rows) else []
            if Jc:
                rz = np.array([q.f(r.get("Pz_12")) for r in Jc]); yy = q.col(Jc, "NBR_k+3"); ok = ~np.isnan(rz) & ~np.isnan(yy)
                L.append("     Spearman rain z (years +1,+2) vs NBR +3: %+.2f (n=%d)" % (spearmanr(rz[ok], yy[ok])[0], ok.sum()))
    # difference forest - maquis
    L.append("  Difference maquis minus forest (cluster bootstrap, 95% CI):")
    for nm in ("NBR_k+3", "NDVI_k+3"):
        v = q.col(rows, nm); cl_all = q.clu(rows)
        m1, m0 = cls == "maquis", cls == "forest"
        d, lo, hi, _, _ = q.boot_diff(v[m1], cl_all[m1], v[m0], cl_all[m0], q.med, rng)
        d2, lo2, hi2, _, _ = q.boot_diff(v[m1], cl_all[m1], v[m0], cl_all[m0], q.sh(0.9), rng)
        L.append("     %s median %+.3f (%+.3f to %+.3f) | share below 0.90 %+.1f pp (%+.1f to %+.1f)" % (nm, d, lo, hi, d2, lo2, hi2))
    L.append("")
    L.append("F. PRE-FIRE HISTORICAL MASK (ESRI class of the year before the fire; fires 2018-2022 only)")
    yr = np.array([int(float(r["fire_year"])) for r in rows])
    pT, pR = q.col(rows, "pre_T"), q.col(rows, "pre_R")
    late = (yr >= 2018) & ~np.isnan(pT)
    nat = late & ((pT + np.nan_to_num(pR)) >= 0.5)
    tre = late & (pT >= 0.5)
    L.append("   fires 2018-2022 with an ESRI pre-fire layer: %d patches; predominantly tree/rangeland before the fire: %d; predominantly trees: %d" % (late.sum(), nat.sum(), tre.sum()))
    cl_all = q.clu(rows)
    for lab, sel in (("all patches 2018-2022", late), ("pre-fire tree/rangeland >= 50%", nat), ("pre-fire trees >= 50%", tre), ("all patches before 2018", yr < 2018)):
        parts = []
        for nm in ("NDVI_k+3", "NBR_k+3"):
            v = q.col(rows, nm)[sel]; v = v[~np.isnan(v)]
            parts.append("%s median %.3f, below 0.90: %.1f%%" % (nm, np.median(v) if len(v) else np.nan, 100 * np.mean(v < 0.9) if len(v) else np.nan))
        L.append("   %-34s n=%4d | %s" % (lab, sel.sum(), " | ".join(parts)))
    for nm in ("NBR_k+3", "NDVI_k+3"):
        v = q.col(rows, nm)
        d, lo, hi, _, _ = q.boot_diff(v[nat], cl_all[nat], v[late & ~nat], cl_all[late & ~nat], q.med, rng)
        L.append("   %s median, masked minus excluded patches (2018-2022): %+.3f (%+.3f to %+.3f)" % (nm, d, lo, hi))
    L.append("   READING: if the masked subset recovers as fast as all patches, WorldCover-2020 survivorship is unlikely to explain the fast recovery for these fires.")
    L.append("   LIMIT: only fires after the first ESRI year (2017) can be checked this way; for earlier fires a Hansen 2000 / MCD12Q1 2001 mask would be needed.")
    L.append("")
    L.append("G. HANSEN TREE COVER 2000 (canopy >5 m; 30 m averaged to 250 m). Forest only - Hansen does not represent low maquis.")
    ex = os.path.join(os.path.dirname(csvp), "..", "hansen_exclusion_by_wilaya.csv")
    if os.path.exists(ex):
        er = q.read_csv(ex)
        tb = sum(int(r["burned_HF_cells"]) for r in er); nb = sum(int(r["burned_HF_in_natural"]) for r in er)
        tu = sum(int(r["unburned_HF_cells"]) for r in er); nu = sum(int(r["unburned_HF_in_natural"]) for r in er)
        L.append("   Cells with tree cover 2000 >= 30%% in the seven wilayas: burned 2001-2020: %d, of which inside the 2020 natural mask: %d (%.1f%%); never burned: %d, inside: %d (%.1f%%)" % (
            tb, nb, 100.0 * nb / max(tb, 1), tu, nu, 100.0 * nu / max(tu, 1)))
        L.append("   -> a lower retention among burned than unburned high-canopy cells would indicate possible survivorship (permanent loss before 2020 excluded from the sample).")
    tc = q.col(rows, "tc2000") if "tc2000" in rows[0] else np.full(len(rows), np.nan)
    if np.isfinite(tc).sum() > 50:
        early = yr < 2018
        for lab, sel in (("fires 2006-2017, tree cover 2000 >= 30%", early & (tc >= 30)), ("fires 2006-2017, tree cover 2000 < 30%", early & (tc < 30)), ("fires 2006-2017, tree cover 2000 >= 60%", early & (tc >= 60)),
                         ("all fires, tree cover 2000 >= 30%", tc >= 30), ("all fires, tree cover 2000 < 30%", tc < 30)):
            parts = []
            for nm in ("NDVI_k+3", "NBR_k+3"):
                v = q.col(rows, nm)[sel]; v = v[~np.isnan(v)]
                parts.append("%s median %.3f, below 0.90: %.1f%%" % (nm, np.median(v) if len(v) else np.nan, 100 * np.mean(v < 0.9) if len(v) else np.nan))
            T, Ev = [], []
            for r, m in zip(rows, sel):
                if m:
                    sp = q.spell([q.f(r["NBR_k%+d" % k]) for k in KS], 0.90)
                    if sp:
                        T.append(sp[0]); Ev.append(sp[1])
            kmc = q.km_curve(np.array(T), np.array(Ev)) if T else [np.nan] * 5
            L.append("   %-42s n=%4d | %s | NBR KM by +3: %.0f%%" % (lab, sel.sum(), " | ".join(parts), 100 * kmc[2]))
        hi_, lo_ = early & (tc >= 30), early & (tc < 30)
        for nm in ("NBR_k+3", "NDVI_k+3"):
            v = q.col(rows, nm)
            d, lo, hi, _, _ = q.boot_diff(v[hi_], cl_all[hi_], v[lo_], cl_all[lo_], q.med, rng)
            L.append("   %s median, tree cover >=30%% minus <30%% (fires 2006-2017): %+.3f (%+.3f to %+.3f)" % (nm, d, lo, hi))
    else:
        L.append("   (no tree-cover values: Hansen layer not readable - give the path of the tile with the environment variable HANSEN_TIF, or check internet access)")
    os.makedirs(outdir, exist_ok=True)
    open(os.path.join(outdir, "REVIEW_TESTS_heavy_report.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    log("\n".join(L))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        src = "/mnt/user-data/uploads/VEGETATION est/Robustness_review/POOLED/patches_B2.csv"
        HERE = "/mnt/attach/outputs"
        rng = np.random.default_rng(5)
        rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
        for r in rows:
            r["shrub"] = round(float(rng.random()), 3)
            fy = int(float(r["fire_year"]))
            r["pre_T"] = round(float(rng.random() * .7), 3) if fy >= 2018 else ""
            r["pre_R"] = round(float(rng.random() * .3), 3) if fy >= 2018 else ""
            r["tc2000"] = round(float(rng.random() * 90), 1)
        os.makedirs("/tmp/s32b", exist_ok=True)
        with open("/tmp/s32b/p.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        q = load_module("q32a", "32a_Review_tests_quick.py") if os.path.exists(os.path.join(HERE, "32a_Review_tests_quick.py")) else None
        if q is None:
            HERE = "/home/claude/s32"; q = load_module("q32a", "32a_Review_tests_quick.py"); HERE = "/mnt/attach/outputs"
        # 28 is in /mnt/attach/outputs
        analyse("/tmp/s32b/p.csv", "/tmp/s32b", "/mnt/user-data/uploads/VEGETATION est/Climate_drought_drivers/POOLED/patch_climate.csv", q)
        print("SELFTEST OK")
    else:
        csvp = os.path.join(OUT, "POOLED", "patches_B2x.csv")
        if "--analyse-only" not in sys.argv:
            csvp = run_pipeline()
        analyse(csvp, OUT, CLIM)
