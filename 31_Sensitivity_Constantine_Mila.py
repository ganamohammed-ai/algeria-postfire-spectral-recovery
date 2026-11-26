# -*- coding: utf-8 -*-
"""
31_Sensitivity_Constantine_Mila.py
Sensitivity analysis: the same event-study pipeline (script 26, main configuration B2) on Constantine and Mila, kept OUT of the pooled
results, and a comparison with the seven-wilaya main analysis.

 1  runs 26_Robustness_review.py for Constantine and Mila with its own output folder (the main results are not touched);
 2  compares the two groups: patches, median ratio at +1,+2,+3,+5 (cluster bootstrap CI, cluster = wilaya x fire year), share below 0.90
    at +3, by fire order, and the difference in medians (sensitivity group minus main group) with a cluster-bootstrap CI;
 3  pooled nine-wilaya medians for reference.
Needs 21_* ... 26_* in the same folder.   Usage: python 31_Sensitivity_Constantine_Mila.py [--compare-only] [--selftest]
"""
import os, sys, csv, importlib.util, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = r"C:\Users\User25\Desktop\VEGETATION est\Sensitivity_Constantine_Mila"
MAIN_CSV = r"C:\Users\User25\Desktop\VEGETATION est\Robustness_review\POOLED\patches_B2.csv"
SENS_WIL = ["Constantine", "Mila"]
KS = [1, 2, 3, 5]
NBOOT = 1000


def log(*a):
    print(" ".join(str(x) for x in a), flush=True)


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def med_ci(v, cl, rng, nboot=NBOOT):
    ok = ~np.isnan(v)
    v, cl = v[ok], cl[ok]
    if len(v) < 5:
        return np.nan, np.nan, np.nan, len(v)
    uc = np.unique(cl)
    mem = {c: np.nonzero(cl == c)[0] for c in uc}
    bs = []
    for _ in range(nboot):
        ii = np.concatenate([mem[c] for c in rng.choice(uc, len(uc), replace=True)])
        bs.append(np.median(v[ii]))
    return float(np.median(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)


def diff_ci(v1, c1, v2, c2, rng, nboot=NBOOT):
    ok1, ok2 = ~np.isnan(v1), ~np.isnan(v2)
    v1, c1, v2, c2 = v1[ok1], c1[ok1], v2[ok2], c2[ok2]
    if len(v1) < 5 or len(v2) < 5:
        return np.nan, np.nan, np.nan
    u1, u2 = np.unique(c1), np.unique(c2)
    m1 = {c: np.nonzero(c1 == c)[0] for c in u1}
    m2 = {c: np.nonzero(c2 == c)[0] for c in u2}
    d = []
    for _ in range(nboot):
        i1 = np.concatenate([m1[c] for c in rng.choice(u1, len(u1), replace=True)])
        i2 = np.concatenate([m2[c] for c in rng.choice(u2, len(u2), replace=True)])
        d.append(np.median(v1[i1]) - np.median(v2[i2]))
    return float(np.median(v1) - np.median(v2)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def col(rows, name):
    return np.array([num(r.get(name)) for r in rows], float)


def cluster(rows):
    return np.array(["%s_%s" % (r["wilaya"], int(float(r["fire_year"]))) for r in rows])


def group_block(label, rows, rng):
    L = ["  %s: %d patches (%d fire events), wilayas: %s" % (label, len(rows), len(set(cluster(rows))), ", ".join(sorted(set(r["wilaya"] for r in rows))))]
    cl = cluster(rows)
    for idx in ("NBR", "NDVI"):
        parts = []
        for k in KS:
            m, lo, hi, n = med_ci(col(rows, "%s_k%+d" % (idx, k)), cl, rng)
            parts.append("+%d: %.3f (%.3f-%.3f, n=%d)" % (k, m, lo, hi, n) if not np.isnan(m) else "+%d: n/a" % k)
        L.append("     %s median ratio  %s" % (idx, " | ".join(parts)))
        v3 = col(rows, "%s_k+3" % idx)
        v3 = v3[~np.isnan(v3)]
        if len(v3):
            L.append("     %s share below 0.90 at +3: %.1f%% (n=%d)" % (idx, 100 * np.mean(v3 < 0.90), len(v3)))
    for o in ("n=1", "n=2", "n=3+"):
        sub = [r for r in rows if r["order"] == o]
        v = col(sub, "NBR_k+3")
        v = v[~np.isnan(v)]
        L.append("     fire order %s: %d patches | NBR median at +3: %s" % (o, len(sub), "%.3f" % np.median(v) if len(v) >= 5 else "n/a (fewer than 5)"))
    return L


def compare(main_rows, sens_rows, outdir):
    rng = np.random.default_rng(31)
    L = ["SENSITIVITY: %s versus the seven-wilaya main analysis (B2, %s)" % (" and ".join(SENS_WIL), datetime.date.today().isoformat()), ""]
    L += group_block("Main (seven wilayas)", main_rows, rng)
    L.append("")
    L += group_block("Sensitivity group", sens_rows, rng)
    for w in sorted(set(r["wilaya"] for r in sens_rows)):
        sub = [r for r in sens_rows if r["wilaya"] == w]
        L.append("")
        L += group_block("  " + w, sub, rng)
    L.append("")
    L += group_block("Pooled (main + sensitivity group)", main_rows + sens_rows, rng)
    L.append("")
    L.append("Difference in median ratio (sensitivity group minus main), cluster-bootstrap 95% CI")
    cm, cs = cluster(main_rows), cluster(sens_rows)
    for idx in ("NBR", "NDVI"):
        for k in KS:
            d, lo, hi = diff_ci(col(sens_rows, "%s_k%+d" % (idx, k)), cs, col(main_rows, "%s_k%+d" % (idx, k)), cm, rng)
            if np.isnan(d):
                L.append("  %s +%d: n/a" % (idx, k))
            else:
                L.append("  %s +%d: %+.3f (%+.3f to %+.3f)%s" % (idx, k, d, lo, hi, "  <-- CI excludes 0" if lo > 0 or hi < 0 else ""))
    L.append("")
    L.append("READING")
    L.append("  - These wilayas are drier and more inland; they hold few natural cells (script 20: Constantine 1202 natural cells), so intervals are wide and small samples (<5 patches) are not summarised.")
    L.append("  - They are not part of the pooled estimates in the paper; this is a robustness check that the conclusions do not depend on the seven coastal wilayas.")
    os.makedirs(outdir, exist_ok=True)
    open(os.path.join(outdir, "SENSITIVITY_report.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    log("\n".join(L))


def write_patches_from_cache(M, cache_path, out_csv):
    """patch table of the main configuration straight from the cache (if script 26 failed after saving it)."""
    import pickle
    with open(cache_path, "rb") as fh:
        cfg_rows, placebo, fast, done = pickle.load(fh)
    Jm = M.join2(cfg_rows[M.MAIN]["NDVI"], cfg_rows[M.MAIN]["NBR"])
    KSM, IK = M.KS, M.IK
    rows = []
    for r in Jm:
        d = {"wilaya": r["wilaya"], "fire_year": r["year"], "order": r["n"], "patch": r["label"], "cells": r["ncells"], "elev_m": round(r["elev"], 1),
             "severity_old": round(r["sev"], 4), "dNBR": "" if np.isnan(r["sevd"]) else round(r["sevd"], 4), "RdNBR": "" if np.isnan(r["sevr"]) else round(r["sevr"], 4)}
        for pref, key in (("NDVI", "aN"), ("NBR", "aB")):
            for k in KSM:
                v = r[key][IK[k]]
                d["%s_k%+d" % (pref, k)] = "" if np.isnan(v) else round(float(v), 4)
        rows.append(d)
    M.wcsv(out_csv, rows)
    return rows


def run_pipeline():
    spec = importlib.util.spec_from_file_location("rob26", os.path.join(HERE, "26_Robustness_review.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    M.OUT_ROOT = OUT
    os.makedirs(OUT, exist_ok=True)
    sys.argv = [sys.argv[0], "--wilayas", ",".join(SENS_WIL)]
    try:
        M.main()
    except Exception as ex:
        import traceback
        log("script 26 failed after/while building the report:", ex)
        log(traceback.format_exc())
    pdir = os.path.join(OUT, "POOLED")
    csvp = os.path.join(pdir, "patches_B2.csv")
    if not os.path.exists(csvp):
        cache = os.path.join(pdir, "cache_rows.pkl")
        if os.path.exists(cache):
            log("rebuilding the patch table from the cache")
            write_patches_from_cache(M, cache, csvp)
    return csvp


def main():
    os.makedirs(OUT, exist_ok=True)
    csvp = os.path.join(OUT, "POOLED", "patches_B2.csv")
    if "--compare-only" not in sys.argv:
        csvp = run_pipeline()
    if not os.path.exists(csvp):
        raise SystemExit("No patch table for the sensitivity wilayas (see the log).")
    compare(read_csv(MAIN_CSV), read_csv(csvp), OUT)
    log("Done.")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        p = "/mnt/user-data/uploads/VEGETATION est/Robustness_review/POOLED/patches_B2.csv"
        rows = read_csv(p)
        main_rows = [r for r in rows if r["wilaya"] not in ("Souk Ahras", "Guelma")]
        sens = [r for r in rows if r["wilaya"] in ("Souk Ahras", "Guelma")]
        SENS_WIL[:] = ["Souk Ahras", "Guelma"]
        compare(main_rows, sens, "/tmp/s31test")
        print("SELFTEST OK")
    else:
        main()
