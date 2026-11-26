# -*- coding: utf-8 -*-
"""
35_Final_checks.py  -  runs WITHOUT GDAL, from tables already produced:
   Review_tests/POOLED/patches_B2x.csv   (script 32b)
   Climate_drought_drivers/POOLED/patch_climate.csv   (script 28)
Outputs (folder Final_checks): FINAL_CHECKS_report.txt, tables as csv.
A. Kaplan-Meier with the corrected censoring rule: a patch whose last observed post-fire year is L can only
   contribute a recovery START up to L-1 (the start needs the next year observed), so a non-recovered patch is
   censored at L-1.  The older rule censored at L ("orig").  Both are printed; "orig" reproduces earlier numbers.
B. Logistic regression of the slow tail (NBR ratio at +3 < 0.90) with wilaya x fire-year cluster-robust SE and
   cluster-bootstrap intervals.
C. Forest vs maquis for fires after 2020 (the 2020 land cover is then a pre-fire class).
"""
import os, sys, math
import numpy as np, pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1: BASE = sys.argv[1].strip().strip('"').rstrip("\\/ ")
P_PATCH = os.path.join(BASE, "Review_tests", "POOLED", "patches_B2x.csv")
P_CLIM = os.path.join(BASE, "Climate_drought_drivers", "POOLED", "patch_climate.csv")
OUT = os.path.join(BASE, "Final_checks"); os.makedirs(OUT, exist_ok=True)
L = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)

d = pd.read_csv(P_PATCH, encoding="utf-8-sig")
c = pd.read_csv(P_CLIM, encoding="utf-8-sig")
d = d.merge(c, on=["wilaya", "fire_year", "patch"], how="left")
d["cluster"] = d["wilaya"] + "_" + d["fire_year"].astype(str)
d["maquis"] = (d["shrub"] >= 0.5).astype(int)
log("patches", len(d), "clusters", d["cluster"].nunique(), "maquis", int(d["maquis"].sum()))

# ---------------- A. Kaplan-Meier -----------------
def spells(df, idx, thr, corrected):
    V = df[["%s_k+%d" % (idx, k) for k in range(1, 6)]].values
    T, E, keep = [], [], []
    for j, v in enumerate(V):
        if np.isnan(v[0]) or v[0] >= thr: continue
        last = max(i for i in range(5) if not np.isnan(v[i])) + 1
        ev = None
        for i in range(4):
            if not np.isnan(v[i]) and not np.isnan(v[i + 1]) and v[i] >= thr and v[i + 1] >= thr: ev = i + 1; break
        if ev: T.append(ev); E.append(1)
        else: T.append(max(1, last - 1) if corrected else last); E.append(0)
        keep.append(df.index[j])
    return np.array(T), np.array(E), keep

def km_curve(T, E):
    s = 1.0; out = {}
    for k in range(1, 5):
        n = (T >= k).sum(); dd = ((T == k) & (E == 1)).sum()
        if n > 0: s *= 1 - dd / n
        out[k] = 100 * (1 - s)
    return out

def logrank(Tl, El):
    """Tl, El: lists of arrays (one per group). Returns chi2, df, p."""
    allT = np.concatenate(Tl); times = np.unique(allT[np.concatenate(El) == 1])
    g = len(Tl); O = np.zeros(g); Ex = np.zeros(g); V = np.zeros((g, g))
    for t in times:
        n_i = np.array([(T >= t).sum() for T in Tl], float); d_i = np.array([((T == t) & (E == 1)).sum() for T, E in zip(Tl, El)], float)
        n = n_i.sum(); dd = d_i.sum()
        if n < 2: continue
        O += d_i; Ex += dd * n_i / n
        f = dd * (n - dd) / (n - 1) / n ** 2 if n > 1 else 0
        for a in range(g):
            for b in range(g): V[a, b] += f * (n_i[a] * (n if a == b else 0) - n_i[a] * n_i[b])
    Z = (O - Ex)[:-1]; Vr = V[:-1, :-1]
    chi = float(Z @ np.linalg.pinv(Vr) @ Z); return chi, g - 1, float(stats.chi2.sf(chi, g - 1))

def km_row(df, idx, thr, label):
    r = {"group": label, "index": idx, "thr": thr}
    for corrected in (False, True):
        T, E, _ = spells(df, idx, thr, corrected)
        cv = km_curve(T, E) if len(T) else {2: np.nan, 3: np.nan, 4: np.nan}
        tag = "corr" if corrected else "orig"
        r["dip"] = len(T)
        for k in (2, 3, 4): r["KM%d_%s" % (k, tag)] = round(cv[k], 1)
    return r

rows = []
log("\nA. KAPLAN-MEIER (orig = censoring at last observed year; corr = at last observed year minus one)")
for idx in ("NBR", "NDVI"):
    for thr in (0.85, 0.90, 0.95): rows.append(km_row(d, idx, thr, "all"))
for idx in ("NBR", "NDVI"):
    rows.append(km_row(d[d["maquis"] == 0], idx, 0.90, "forest")); rows.append(km_row(d[d["maquis"] == 1], idx, 0.90, "maquis"))
# Hansen groups
m1 = d["fire_year"] <= 2017
for lab, msk in [("tc2000>=30, fires 2006-2017", m1 & (d["tc2000"] >= 30)), ("tc2000<30, fires 2006-2017", m1 & (d["tc2000"] < 30)),
                 ("tc2000>=60, fires 2006-2017", m1 & (d["tc2000"] >= 60)), ("tc2000>=30, all fires", d["tc2000"] >= 30), ("tc2000<30, all fires", d["tc2000"] < 30)]:
    rows.append(km_row(d[msk], "NBR", 0.90, lab))
# severity classes (8 equal-count bins of dNBR over all patches)
d["sevbin"] = pd.qcut(d["dNBR"], 8, labels=False) + 1
for b in range(1, 9): rows.append(km_row(d[d["sevbin"] == b], "NBR", 0.90, "dNBR class %d" % b))
# RdNBR terciles among NBR dip patches and dNBR terciles / fire order with log-rank
def terciles_km(df, col, label, among_dip=True):
    T0, E0, keep = spells(df, "NBR", 0.90, False)
    q = pd.qcut(df.loc[keep, col], 3, labels=False) if among_dip else pd.qcut(df[col], 3, labels=False).loc[keep]
    res = {}
    for corrected in (False, True):
        T, E, _ = spells(df, "NBR", 0.90, corrected)
        Tl = [T[(q == g).values] for g in range(3)]; El = [E[(q == g).values] for g in range(3)]
        lr = logrank(Tl, El)
        res["corr" if corrected else "orig"] = ([float(round(km_curve(a, b)[3], 1)) for a, b in zip(Tl, El)], [len(a) for a in Tl], lr)
    return res
for col, ad in (("dNBR", True), ("RdNBR", False)):
    r = terciles_km(d, col, col, ad)
    for tag in ("orig", "corr"): log("terciles of %s (%s) [%s]: KM by +3 %s | n %s | log-rank chi2 %.2f df %d p %.3f" % (col, "among NBR dip patches" if ad else "over all patches", tag, [float(x) for x in r[tag][0]], r[tag][1], *r[tag][2]))
for corrected in (False, True):
    T, E, keep = spells(d, "NBR", 0.90, corrected); o = d.loc[keep, "order"].values
    gs = ["n=1", "n=2", "n=3+"]
    Tl = [T[o == g] for g in gs]; El = [E[o == g] for g in gs]
    log("fire order [%s]: KM by +3 %s | n %s | log-rank p %.3f" % ("corr" if corrected else "orig", [float(round(km_curve(a, b)[3], 1)) for a, b in zip(Tl, El)], [len(a) for a in Tl], logrank(Tl, El)[2]))
    T, E, keep = spells(d, "NDVI", 0.90, corrected); o = d.loc[keep, "order"].values
    Tl = [T[o == g] for g in gs]; El = [E[o == g] for g in gs]
    log("   NDVI fire order [%s]: KM by +3 %s | n %s | log-rank p %.3f" % ("corr" if corrected else "orig", [float(round(km_curve(a, b)[3], 1)) for a, b in zip(Tl, El)], [len(a) for a in Tl], logrank(Tl, El)[2]))
tab = pd.DataFrame(rows); tab.to_csv(os.path.join(OUT, "table_KM_corrected.csv"), index=False, encoding="utf-8-sig")
log(tab.to_string(index=False))

# ---------------- B. Logistic regression of the slow tail -----------------
def irls(X, y, it=50):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        eta = X @ b; p = 1 / (1 + np.exp(-eta)); W = p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None]); g = X.T @ (y - p)
        step = np.linalg.solve(H, g); b = b + step
        if np.max(np.abs(step)) < 1e-8: break
    return b

def fit_cluster(X, y, cl):
    b = irls(X, y); p = 1 / (1 + np.exp(-(X @ b))); W = p * (1 - p)
    A = np.linalg.inv(X.T @ (X * W[:, None]))
    ids = np.unique(cl); Bm = np.zeros((X.shape[1], X.shape[1]))
    for u in ids:
        s = X[cl == u].T @ (y - p)[cl == u]; Bm += np.outer(s, s)
    G = len(ids); n, k = X.shape
    V = A @ Bm @ A * (G / (G - 1)) * ((n - 1) / (n - k))
    return b, np.sqrt(np.diag(V))

dd = d[d["NBR_k+3"].notna() & d["Pz_12"].notna()].copy()
dd["y"] = (dd["NBR_k+3"] < 0.90).astype(float)
dd["y21"] = (dd["fire_year"] == 2021).astype(float)
dd["o2"] = (dd["order"] == "n=2").astype(float); dd["o3"] = (dd["order"] == "n=3+").astype(float)
dd["logsize"] = np.log(dd["cells"])
cont = [("dNBR (per SD)", "dNBR"), ("rain z of years +1,+2 (per SD)", "Pz_12"), ("elevation (per SD)", "elev_m"), ("log patch size (per SD)", "logsize")]
bins = [("maquis (vs forest)", "maquis"), ("fire order 2 (vs 1)", "o2"), ("fire order 3+ (vs 1)", "o3"), ("fire year 2021", "y21")]
names = [a for a, _ in cont] + [a for a, _ in bins]
Xc = np.column_stack([(dd[col] - dd[col].mean()) / dd[col].std() for _, col in cont] + [dd[col].values for _, col in bins])
X = np.column_stack([np.ones(len(dd)), Xc]); y = dd["y"].values; cl = dd["cluster"].values
b, se = fit_cluster(X, y, cl)
log("\nB. LOGISTIC REGRESSION: slow tail = NBR ratio at +3 < 0.90; n=%d, events=%d (%.1f%%), clusters=%d" % (len(dd), int(y.sum()), 100 * y.mean(), len(np.unique(cl))))
rng = np.random.default_rng(7); ids = np.unique(cl); idx_by = {u: np.where(cl == u)[0] for u in ids}
boot = []
for _ in range(1000):
    pick = rng.choice(ids, len(ids)); ii = np.concatenate([idx_by[u] for u in pick])
    try: boot.append(irls(X[ii], y[ii]))
    except Exception: pass
boot = np.array(boot)
res = []
for j, nm in enumerate(["intercept"] + names):
    if j == 0: continue
    lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
    r = {"term": nm, "OR": round(math.exp(b[j]), 2), "robust_CI_lo": round(math.exp(b[j] - 1.96 * se[j]), 2), "robust_CI_hi": round(math.exp(b[j] + 1.96 * se[j]), 2),
         "boot_CI_lo": round(math.exp(lo), 2), "boot_CI_hi": round(math.exp(hi), 2), "p_robust": round(2 * stats.norm.sf(abs(b[j] / se[j])), 3)}
    res.append(r); log("  %-34s OR %.2f  robust 95%% CI %.2f-%.2f | bootstrap 95%% CI %.2f-%.2f | p %.3f" % (nm, r["OR"], r["robust_CI_lo"], r["robust_CI_hi"], r["boot_CI_lo"], r["boot_CI_hi"], r["p_robust"]))
pd.DataFrame(res).to_csv(os.path.join(OUT, "table_logistic_slow_tail.csv"), index=False, encoding="utf-8-sig")
pr = 1 / (1 + np.exp(-(X @ b)))
from scipy.stats import rankdata
r_ = rankdata(pr); n1 = y.sum(); n0 = len(y) - n1
log("  AUC %.3f" % ((r_[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)))
# model without dNBR (to see its contribution) and with dNBR only
for lab, cols in [("dNBR only", [1]), ("maquis only", [1 + len(cont) + 0])]:
    Xs = np.column_stack([np.ones(len(dd)), Xc[:, [c_ - 1 for c_ in cols]]]); bs, ses = fit_cluster(Xs, y, cl)
    log("  univariable %-12s OR %.2f (%.2f-%.2f)" % (lab, math.exp(bs[1]), math.exp(bs[1] - 1.96 * ses[1]), math.exp(bs[1] + 1.96 * ses[1])))
# same model restricted to forest
f = (dd["maquis"] == 0).values
cols = [i for i, n in enumerate(names) if n != "maquis (vs forest)"]
Xf = np.column_stack([np.ones(f.sum()), Xc[f][:, cols]]); bf, sef = fit_cluster(Xf, y[f], cl[f])
log("  FOREST ONLY (n=%d, events=%d)" % (f.sum(), int(y[f].sum())))
for j, i in enumerate(cols): log("     %-34s OR %.2f (%.2f-%.2f)" % (names[i], math.exp(bf[j + 1]), math.exp(bf[j + 1] - 1.96 * sef[j + 1]), math.exp(bf[j + 1] + 1.96 * sef[j + 1])))

# ---------------- C. forest vs maquis for fires after 2020 -----------------
log("\nC. FIRES AFTER 2020 (2020 land cover is a pre-fire class)")
post = d[d["fire_year"] >= 2021]
for nm, g in (("forest", post[post["maquis"] == 0]), ("maquis", post[post["maquis"] == 1])):
    n = g["NBR_k+3"].notna().sum()
    log("  %s: patches %d, clusters %d | NBR+2 median %.3f | NBR+3 median %.3f (n=%d), share <0.90 %.1f%% | NDVI+3 median %.3f, <0.90 %.1f%%" % (
        nm, len(g), g["cluster"].nunique(), g["NBR_k+2"].median(), g["NBR_k+3"].median(), n, 100 * (g["NBR_k+3"] < 0.9).sum() / max(n, 1), g["NDVI_k+3"].median(), 100 * (g["NDVI_k+3"] < 0.9).sum() / max(g["NDVI_k+3"].notna().sum(), 1)))
pre = d[d["fire_year"] <= 2020]
for nm, g in (("forest", pre[pre["maquis"] == 0]), ("maquis", pre[pre["maquis"] == 1])):
    n = g["NBR_k+3"].notna().sum()
    log("  (fires <=2020) %s: patches %d | NBR+3 median %.3f, share <0.90 %.1f%%" % (nm, len(g), g["NBR_k+3"].median(), 100 * (g["NBR_k+3"] < 0.9).sum() / n))
open(os.path.join(OUT, "FINAL_CHECKS_report.txt"), "w", encoding="utf-8").write("\n".join(L))
print("\nDone. Report:", os.path.join(OUT, "FINAL_CHECKS_report.txt"))
