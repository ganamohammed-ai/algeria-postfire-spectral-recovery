# -*- coding: utf-8 -*-
"""
32a_Review_tests_quick.py - quick tests requested in the review of the manuscript (no raster reading; runs in a minute).
 A  recovery-threshold sensitivity (0.85, 0.90, 0.95): share below the threshold at +3 and Kaplan-Meier recovery of dip patches
 B  short refire intervals under cluster bootstrap (cluster = wilaya x year of the second fire), from cache_rows.pkl of script 26
 C  fires of 2021: Bejaia alone (2021 vs other years), and all analyses without Bejaia (medians, shares, and the 2021 coefficient of script 28)
 D  RdNBR: rank correlation with the outcomes and recovery by RdNBR tercile (compared with dNBR)
Needs: 26 patches_B2.csv, 28_Climate_drought_drivers.py + its patch_climate.csv (for C), cache_rows.pkl (for B). Same folder as 26/28.
Usage: python 32a_Review_tests_quick.py [--selftest]
"""
import os, sys, csv, pickle, importlib.util, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\Users\User25\Desktop\VEGETATION est"
P_CSV = os.path.join(ROOT, "Robustness_review", "POOLED", "patches_B2.csv")
CACHE = os.path.join(ROOT, "Robustness_review", "POOLED", "cache_rows.pkl")
CLIM = os.path.join(ROOT, "Climate_drought_drivers", "POOLED", "patch_climate.csv")
OUT = os.path.join(ROOT, "Review_tests")
KS = [1, 2, 3, 4, 5]
NBOOT = 1000


def log(*a):
    print(" ".join(str(x) for x in a), flush=True)


def f(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def col(rows, name):
    return np.array([f(r.get(name)) for r in rows], float)


def clu(rows):
    return np.array(["%s_%d" % (r["wilaya"], int(float(r["fire_year"]))) for r in rows])


def spell(v, thr):
    """v: ratios +1..+5. dip patch -> (time, event); recovery = first k with >= thr in k and k+1 (dated k)."""
    if np.isnan(v[0]) or v[0] >= thr:
        return None
    last = max(i for i in range(5) if not np.isnan(v[i])) + 1
    for i in range(4):
        if not np.isnan(v[i]) and not np.isnan(v[i + 1]) and v[i] >= thr and v[i + 1] >= thr:
            return i + 1, 1
    return last, 0


def km_curve(t, e):
    s, out = 1.0, []
    for k in KS:
        n = int(np.sum(t >= k)); d = int(np.sum((t == k) & (e == 1)))
        if n > 0 and d > 0:
            s *= 1 - d / n
        out.append(1 - s)
    return out


def boot_diff(v1, c1, v2, c2, stat, rng, nboot=NBOOT):
    ok1, ok2 = ~np.isnan(v1), ~np.isnan(v2)
    v1, c1, v2, c2 = v1[ok1], c1[ok1], v2[ok2], c2[ok2]
    if len(v1) < 5 or len(v2) < 5:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    u1, u2 = np.unique(c1), np.unique(c2)
    m1 = {c: np.nonzero(c1 == c)[0] for c in u1}
    m2 = {c: np.nonzero(c2 == c)[0] for c in u2}
    d = []
    for _ in range(nboot):
        i1 = np.concatenate([m1[c] for c in rng.choice(u1, len(u1), replace=True)])
        i2 = np.concatenate([m2[c] for c in rng.choice(u2, len(u2), replace=True)])
        d.append(stat(v1[i1]) - stat(v2[i2]))
    d = np.array(d)
    return stat(v1) - stat(v2), np.percentile(d, 2.5), np.percentile(d, 97.5), np.percentile(d, 5), np.percentile(d, 95)


med = lambda v: float(np.median(v))
sh = lambda thr: (lambda v: 100.0 * float(np.mean(v < thr)))


def part_A(rows, L):
    L.append("A. RECOVERY THRESHOLD: dip patches = ratio below the threshold at +1; recovery = ratio >= threshold in two consecutive years (dated at the first year)")
    L.append("   KM 'by +k' = share of dip patches whose qualifying pair starts at or before +k (last possible start +4, which needs the +5 value).")
    csvrows = []
    for idx in ("NBR", "NDVI"):
        for thr in (0.85, 0.90, 0.95):
            T, E = [], []
            below3 = []
            for r in rows:
                v = [f(r["%s_k%+d" % (idx, k)]) for k in KS]
                if not np.isnan(v[2]):
                    below3.append(v[2] < thr)
                sp = spell(v, thr)
                if sp:
                    T.append(sp[0]); E.append(sp[1])
            T, E = np.array(T), np.array(E)
            c = km_curve(T, E)
            L.append("   %s, threshold %.2f: below at +3: %.1f%% | dip patches %d | KM recovered by +2: %.0f%%, +3: %.0f%%, +4(=+5 window): %.0f%%" % (
                idx, thr, 100 * np.mean(below3), len(T), 100 * c[1], 100 * c[2], 100 * c[3]))
            csvrows.append([idx, thr, round(100 * np.mean(below3), 1), len(T), round(100 * c[1]), round(100 * c[2]), round(100 * c[3])])
    return csvrows


def part_B(L, fast):
    L.append("")
    L.append("B. SHORT REFIRE INTERVALS (second fires of script 23 design; cluster = wilaya x year of the second fire; 95% and 90% CI)")
    if not fast:
        L.append("   (cache_rows.pkl not found - skipped)")
        return
    IK = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    rng = np.random.default_rng(32)
    for idx in ("NDVI", "NBR"):
        rr = fast.get(idx, [])
        groups = sorted(set(r["grp"] for r in rr), key=str)
        L.append("   %s: groups %s" % (idx, groups))
        data = {}
        for g in groups:
            sub = [r for r in rr if r["grp"] == g]
            i3 = 6 if len(sub[0]["a"]) == 9 else 2  # KS = -3..+5 -> +3 is index 6
            v = np.array([r["a"][i3] for r in sub], float)
            data[g] = (v, np.array(["%s_%d" % (r.get("wilaya", "?"), r["year2"]) for r in sub]), len(sub))
        for g in groups:
            v = data[g][0]; v = v[~np.isnan(v)]
            L.append("      %-6s patches %3d | median ratio at +3 %.3f | share below 0.90: %.1f%%" % (g, data[g][2], np.median(v) if len(v) else np.nan, 100 * np.mean(v < 0.9) if len(v) else np.nan))
        ref = next((g for g in groups if "5" in str(g)), None)
        for g in groups:
            if g == ref or ref is None:
                continue
            for lab, stat, unit in (("median ratio +3", med, ""), ("share below 0.90 at +3", sh(0.90), " pp")):
                d, lo, hi, l90, h90 = boot_diff(data[g][0], data[g][1], data[ref][0], data[ref][1], stat, rng)
                L.append("      %s vs %s, %s: diff %+.3f%s | cluster-bootstrap 95%% CI %+.3f to %+.3f | 90%% CI %+.3f to %+.3f" % (g, ref, lab, d, unit, lo, hi, l90, h90))
    L.append("   NOTE: the sign convention is group minus reference. Compare with the patch-level results of script 26 (NDVI 1-2 vs 5-8: +6.7 pp, 90% CI +1.7 to +12.8).")


def part_C(rows, L, joined=None, m28=None):
    L.append("")
    L.append("C. FIRES OF 2021 AND BEJAIA")
    yr = np.array([int(float(r["fire_year"])) for r in rows])
    wil = np.array([r["wilaya"] for r in rows])
    cl = clu(rows)
    rng = np.random.default_rng(33)
    for label, sel in (("Bejaia only", wil == "Bejaia"), ("without Bejaia", wil != "Bejaia"), ("all seven wilayas", np.ones(len(rows), bool))):
        m21, mo = sel & (yr == 2021), sel & (yr != 2021)
        L.append("   %s: 2021 patches %d, other years %d" % (label, m21.sum(), mo.sum()))
        for nm in ("NBR_k+3", "NDVI_k+3", "dNBR"):
            v = col(rows, nm)
            for lab, stat in (("median", med), ("share below 0.90" if nm != "dNBR" else "share above 0.38", sh(0.9) if nm != "dNBR" else (lambda x: 100.0 * float(np.mean(x > 0.38))))):
                d, lo, hi, _, _ = boot_diff(v[m21], cl[m21], v[mo], cl[mo], stat, rng)
                a, b = (stat(v[m21][~np.isnan(v[m21])]), stat(v[mo][~np.isnan(v[mo])])) if m21.sum() >= 5 else (np.nan, np.nan)
                L.append("      %-9s %-17s 2021 %.3f | other %.3f | diff %+.3f (95%% CI %+.3f to %+.3f)%s" % (nm, lab, a, b, d, lo, hi, "  <-- CI excludes 0" if lo > 0 or hi < 0 else ""))
    if joined is not None and m28 is not None:
        L.append("   Coefficient of a 2021 indicator in the full model of script 28 (severity, climate, recurrence, site):")
        for label, J in (("all", joined), ("without Bejaia", [r for r in joined if r["wilaya"] != "Bejaia"])):
            for oc in ("NBR_k+3", "NDVI_k+3"):
                try:
                    r = m28.coef_2021(J, oc)
                    L.append("      %-15s %-9s %+.4f (%+.4f to %+.4f) | patches %d, 2021 patches %d" % (label, oc, r[0], r[1], r[2], r[3], r[4]))
                except Exception as ex:
                    L.append("      %s %s failed: %s" % (label, oc, ex))


def part_D(rows, L):
    from scipy.stats import spearmanr
    L.append("")
    L.append("D. RdNBR VERSUS dNBR (independent severity; both control-adjusted, from script 26)")
    d, rd = col(rows, "dNBR"), col(rows, "RdNBR")
    ok = ~np.isnan(d) & ~np.isnan(rd)
    L.append("   Spearman between dNBR and RdNBR: %.2f (n=%d)" % (spearmanr(d[ok], rd[ok])[0], ok.sum()))
    for nm in ("NBR_k+2", "NBR_k+3", "NBR_k+5", "NDVI_k+3"):
        y = col(rows, nm); o = ~np.isnan(y) & ok
        L.append("   %-9s Spearman with dNBR %+.2f | with RdNBR %+.2f" % (nm, spearmanr(d[o], y[o])[0], spearmanr(rd[o], y[o])[0]))
    for sev, lab in ((rd, "RdNBR"), (d, "dNBR")):
        o = ~np.isnan(sev)
        q = np.quantile(sev[o], [1 / 3, 2 / 3])
        t = np.digitize(sev, q)
        y = col(rows, "NBR_k+3")
        L.append("   NBR ratio at +3 by %s tercile (low/mid/high): %s | share below 0.90: %s" % (
            lab, " / ".join("%.3f" % np.nanmedian(y[o & (t == g)]) for g in range(3)), " / ".join("%.1f%%" % (100 * np.nanmean(y[o & (t == g)] < 0.9)) for g in range(3))))
    # KM by RdNBR tercile
    T, E, G = [], [], []
    q = np.quantile(rd[~np.isnan(rd)], [1 / 3, 2 / 3])
    for r in rows:
        v = [f(r["NBR_k%+d" % k]) for k in KS]
        sp = spell(v, 0.90)
        x = f(r["RdNBR"])
        if sp and not np.isnan(x):
            T.append(sp[0]); E.append(sp[1]); G.append(int(np.digitize(x, q)))
    T, E, G = map(np.array, (T, E, G))
    for g, lab in enumerate(("low", "mid", "high")):
        c = km_curve(T[G == g], E[G == g])
        L.append("   KM by RdNBR tercile %-4s dip patches %4d | recovered by +2 %.0f%%, +3 %.0f%%, +4 %.0f%%" % (lab, (G == g).sum(), 100 * c[1], 100 * c[2], 100 * c[3]))


def main():
    p_csv = P_CSV
    L = ["REVIEW TESTS (quick) %s" % datetime.date.today().isoformat(), ""]
    rows = read_csv(p_csv)
    L.append("patches: %d" % len(rows))
    L.append("")
    csvA = part_A(rows, L)
    fast = None
    if os.path.exists(CACHE):
        try:
            with open(CACHE, "rb") as fh:
                fast = pickle.load(fh)[2]
        except Exception as ex:
            L.append("cache could not be read: %s" % ex)
    part_B(L, fast)
    joined = m28 = None
    try:
        spec = importlib.util.spec_from_file_location("m28", os.path.join(HERE, "28_Climate_drought_drivers.py"))
        m28 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m28)
        joined = m28.merge_tables(rows, read_csv(CLIM))
    except Exception as ex:
        L.append("   (script 28 not usable: %s)" % ex)
    part_C(rows, L, joined, m28)
    part_D(rows, L)
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "REVIEW_TESTS_quick_report.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "table_threshold_sensitivity.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["index", "threshold", "share_below_at_+3_%", "dip_patches", "KM_by_+2_%", "KM_by_+3_%", "KM_by_+4_%"]); w.writerows(csvA)
    log("\n".join(L))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        P_CSV = "/mnt/user-data/uploads/VEGETATION est/Robustness_review/POOLED/patches_B2.csv"
        CLIM = "/mnt/user-data/uploads/VEGETATION est/Climate_drought_drivers/POOLED/patch_climate.csv"
        HERE = "/mnt/attach/outputs"
        OUT = "/tmp/s32test"
        CACHE = "/tmp/fake_cache.pkl"
        rng = np.random.default_rng(1)
        fast = {"NDVI": [], "NBR": []}
        for idx in fast:
            for i in range(300):
                g = ["1-2", "3-4", "5-8", "9+"][i % 4]
                fast[idx].append({"wilaya": "W%d" % (i % 5), "year2": 2008 + i % 9, "grp": g, "a": np.array([1, 1, 1, 0.9, 0.93, 0.97, 0.99 - (0.12 if g == "1-2" and rng.random() < .2 else 0), 1.0, 1.0])})
        pickle.dump(({}, {}, fast, []), open(CACHE, "wb"))
        main()
        print("SELFTEST OK")
    else:
        main()
