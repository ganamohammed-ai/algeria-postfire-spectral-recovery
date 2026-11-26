# -*- coding: utf-8 -*-
"""
36_Area_weighted_and_prefire_class.py  -  runs WITHOUT GDAL, from tables already produced:
   Review_tests/POOLED/patches_B2x.csv  (script 32b)   Climate_drought_drivers/POOLED/patch_climate.csv (script 28)
A. Slow tail expressed by number of patches AND by burned area (patch size 'cells' = 250 m x 250 m cells = 6.25 ha each),
   with wilaya x fire-year cluster-bootstrap 95% intervals.
B. Alternative pre-fire vegetation class that does not depend on the 2020 map: Hansen tree cover of 2000 (tc2000).
   Agreement with the WorldCover-2020 shrub mask, slow tail by class, and the logistic odds ratio of the slow tail
   (same model as script 35) with the class replaced / restricted to concordant patches.
Output folder: Area_weighted_prefire_class
"""
import os, sys, math
import numpy as np, pandas as pd
from scipy import stats
BASE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1: BASE = sys.argv[1].strip().strip('"').rstrip("\\/ ")
OUT = os.path.join(BASE, "Area_weighted_prefire_class"); os.makedirs(OUT, exist_ok=True)
L = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)
HA = 6.25
d = pd.read_csv(os.path.join(BASE, "Review_tests", "POOLED", "patches_B2x.csv"), encoding="utf-8-sig")
c = pd.read_csv(os.path.join(BASE, "Climate_drought_drivers", "POOLED", "patch_climate.csv"), encoding="utf-8-sig")
d = d.merge(c, on=["wilaya", "fire_year", "patch"], how="left")
d["cluster"] = d["wilaya"] + "_" + d["fire_year"].astype(str)
d["maquis"] = (d["shrub"] >= 0.5).astype(int)
d["area_ha"] = d["cells"] * HA
log("patches %d | clusters %d | total burned area in analysed patches %.0f ha | median patch %.1f ha" % (len(d), d["cluster"].nunique(), d["area_ha"].sum(), d["area_ha"].median()))
log("maquis: %d patches (%.1f%%), %.1f%% of area" % (d["maquis"].sum(), 100 * d["maquis"].mean(), 100 * d.loc[d["maquis"] == 1, "area_ha"].sum() / d["area_ha"].sum()))
rng = np.random.default_rng(11)

def shares(df, col):
    v = df[df[col].notna()]
    return 100 * (v[col] < 0.90).mean(), 100 * (v["area_ha"] * (v[col] < 0.90)).sum() / v["area_ha"].sum(), len(v), v["area_ha"].sum()

def boot_shares(df, col, B=2000):
    v = df[df[col].notna()].copy(); v["s"] = (v[col] < 0.90).astype(float); v["sa"] = v["s"] * v["area_ha"]
    g = v.groupby("cluster").agg(n=("s", "size"), k=("s", "sum"), A=("area_ha", "sum"), kA=("sa", "sum"))
    n, k, A, kA = g["n"].values, g["k"].values, g["A"].values, g["kA"].values
    P, Q = [], []
    for _ in range(B):
        i = rng.integers(0, len(g), len(g))
        if n[i].sum() == 0: continue
        P.append(100 * k[i].sum() / n[i].sum()); Q.append(100 * kA[i].sum() / A[i].sum())
    return np.percentile(P, [2.5, 97.5]), np.percentile(Q, [2.5, 97.5])

log("\nA. SHARE OF PATCHES BELOW 0.90 (by number of patches vs by burned area; 95% cluster-bootstrap CI)")
rows = []
for lab, df in (("all", d), ("forest", d[d["maquis"] == 0]), ("maquis", d[d["maquis"] == 1])):
    for idx in ("NBR", "NDVI"):
        for k in (1, 2, 3, 5):
            col = "%s_k+%d" % (idx, k); sp, sa, n, A = shares(df, col); cp, ca = boot_shares(df, col)
            rows.append({"group": lab, "index": idx, "year_after_fire": k, "n_patches": n, "area_ha": round(A), "pct_patches": round(sp, 1), "ci_patches": "%.1f-%.1f" % tuple(cp),
                         "pct_area": round(sa, 1), "ci_area": "%.1f-%.1f" % tuple(ca)})
tabA = pd.DataFrame(rows); tabA.to_csv(os.path.join(OUT, "table_area_weighted.csv"), index=False, encoding="utf-8-sig"); log(tabA.to_string(index=False))
# area-weighted medians at +3
log("\nArea-weighted median ratio at +3:")
def wmed(x, w):
    o = np.argsort(x); x, w = x[o], w[o]; cw = np.cumsum(w) / w.sum(); return x[np.searchsorted(cw, 0.5)]
for lab, df in (("all", d), ("forest", d[d["maquis"] == 0]), ("maquis", d[d["maquis"] == 1])):
    for idx in ("NBR", "NDVI"):
        v = df[df["%s_k+3" % idx].notna()]
        log("  %-7s %s +3: median (patches) %.3f | median (area-weighted) %.3f" % (lab, idx, v["%s_k+3" % idx].median(), wmed(v["%s_k+3" % idx].values, v["area_ha"].values)))

# ---------------- B. pre-fire class from Hansen tree cover 2000 -----------------
log("\nB. ALTERNATIVE PRE-FIRE CLASS: Hansen tree cover 2000 (tc2000, mean % in patch)")
log("tc2000 missing in %d patches" % d["tc2000"].isna().sum())
d["hi_tc"] = np.where(d["tc2000"].isna(), np.nan, (d["tc2000"] >= 30).astype(float))
ct = pd.crosstab(d["maquis"].map({0: "WorldCover: forest", 1: "WorldCover: maquis"}), d["hi_tc"].map({1.0: "tc2000>=30", 0.0: "tc2000<30"}))
log(ct.to_string())
v = d[d["hi_tc"].notna()]; agree = ((v["maquis"] == 0) & (v["hi_tc"] == 1)) | ((v["maquis"] == 1) & (v["hi_tc"] == 0))
log("agreement of the two classifications %.1f%% (n=%d)" % (100 * agree.mean(), len(v)))
log("median tc2000: WorldCover forest %.1f | WorldCover maquis %.1f" % (d.loc[d["maquis"] == 0, "tc2000"].median(), d.loc[d["maquis"] == 1, "tc2000"].median()))
d["conc"] = np.nan
d.loc[(d["maquis"] == 0) & (d["hi_tc"] == 1), "conc"] = 0   # forest by both
d.loc[(d["maquis"] == 1) & (d["hi_tc"] == 0), "conc"] = 1   # maquis by both

def irls(X, y, it=50):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-(X @ b))); W = p * (1 - p) + 1e-9
        step = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p)); b = b + step
        if np.max(np.abs(step)) < 1e-8: break
    return b
def fit_cluster(X, y, cl):
    b = irls(X, y); p = 1 / (1 + np.exp(-(X @ b))); W = p * (1 - p); A = np.linalg.inv(X.T @ (X * W[:, None]))
    ids = np.unique(cl); Bm = np.zeros((X.shape[1],) * 2)
    for u in ids:
        s = X[cl == u].T @ (y - p)[cl == u]; Bm += np.outer(s, s)
    G = len(ids); n, k = X.shape
    return b, np.sqrt(np.diag(A @ Bm @ A * (G / (G - 1)) * ((n - 1) / (n - k))))

def model(df, clscol, label, invert=False):
    q = df[df["NBR_k+3"].notna() & df["Pz_12"].notna() & df[clscol].notna()].copy()
    q["y"] = (q["NBR_k+3"] < 0.90).astype(float)
    q["cls"] = q[clscol] if not invert else 1 - q[clscol]
    q["y21"] = (q["fire_year"] == 2021).astype(float); q["o2"] = (q["order"] == "n=2").astype(float); q["o3"] = (q["order"] == "n=3+").astype(float); q["logsize"] = np.log(q["cells"])
    Xc = np.column_stack([(q[c_] - q[c_].mean()) / q[c_].std() for c_ in ("dNBR", "Pz_12", "elev_m", "logsize")] + [q[c_].values for c_ in ("cls", "o2", "o3", "y21")])
    X = np.column_stack([np.ones(len(q)), Xc]); y = q["y"].values; cl = q["cluster"].values
    b, se = fit_cluster(X, y, cl); j = 5
    ids = np.unique(cl); ib = {u: np.where(cl == u)[0] for u in ids}; bt = []
    for _ in range(1000):
        ii = np.concatenate([ib[u] for u in rng.choice(ids, len(ids))])
        try: bt.append(irls(X[ii], y[ii])[j])
        except Exception: pass
    lo, hi = np.percentile(bt, [2.5, 97.5])
    r = {"definition": label, "n": len(q), "events": int(y.sum()), "n_class1": int(q["cls"].sum()), "OR": round(math.exp(b[j]), 2), "robust_CI": "%.2f-%.2f" % (math.exp(b[j] - 1.96 * se[j]), math.exp(b[j] + 1.96 * se[j])),
         "boot_CI": "%.2f-%.2f" % (math.exp(lo), math.exp(hi)), "p": round(2 * stats.norm.sf(abs(b[j] / se[j])), 3)}
    log("  %-52s n=%4d events=%3d class=%3d | OR %.2f robust %s | bootstrap %s | p %.3f" % (label, r["n"], r["events"], r["n_class1"], r["OR"], r["robust_CI"], r["boot_CI"], r["p"]))
    return r
log("\nSlow tail (NBR+3 < 0.90) by class, patches / area:")
rowsB = []
for lab, m in (("WorldCover forest", d["maquis"] == 0), ("WorldCover maquis", d["maquis"] == 1), ("tc2000>=30", d["hi_tc"] == 1), ("tc2000<30", d["hi_tc"] == 0),
               ("tc2000>=60", d["tc2000"] >= 60), ("concordant forest (WC forest & tc>=30)", d["conc"] == 0), ("concordant maquis (WC maquis & tc<30)", d["conc"] == 1)):
    sp, sa, n, A = shares(d[m], "NBR_k+3"); cp, ca = boot_shares(d[m], "NBR_k+3")
    log("  %-40s n=%4d | <0.90: %.1f%% (%.1f-%.1f) by patches, %.1f%% (%.1f-%.1f) by area | NBR+3 median %.3f" % (lab, n, sp, cp[0], cp[1], sa, ca[0], ca[1], d.loc[m, "NBR_k+3"].median()))
    rowsB.append({"class": lab, "n": n, "pct_patches": round(sp, 1), "ci_patches": "%.1f-%.1f" % tuple(cp), "pct_area": round(sa, 1), "ci_area": "%.1f-%.1f" % tuple(ca), "NBR3_median": round(d.loc[m, "NBR_k+3"].median(), 3)})
pd.DataFrame(rowsB).to_csv(os.path.join(OUT, "table_prefire_class_slow_tail.csv"), index=False, encoding="utf-8-sig")
log("\nLogistic odds ratio of the slow tail for the vegetation class (same covariates as script 35):")
R = [model(d, "maquis", "maquis (WorldCover 2020 shrub >= 0.5)"),
     model(d, "hi_tc", "low tree cover 2000 (tc2000 < 30)", invert=True),
     model(d, "conc", "concordant maquis vs concordant forest")]
d["tc60"] = np.where(d["tc2000"].isna(), np.nan, (d["tc2000"] < 60).astype(float))
R.append(model(d, "tc60", "tree cover 2000 < 60"))
pd.DataFrame(R).to_csv(os.path.join(OUT, "table_prefire_class_logistic.csv"), index=False, encoding="utf-8-sig")
open(os.path.join(OUT, "AREA_PREFIRE_report.txt"), "w", encoding="utf-8").write("\n".join(L))
print("\nDone. Report:", os.path.join(OUT, "AREA_PREFIRE_report.txt"))
