# -*- coding: utf-8 -*-
"""29_KM_recovery.py - Kaplan-Meier recovery curves from patches_B2.csv (script 26, configuration B2).
Dip = ratio < 0.90 at +1.  Recovery = first year k (1..5) with ratio >= 0.90 in k and k+1 (two consecutive years; the last observed year may
close a spell only if k+1 is observed).  Patches without recovery are censored at their last observed year.
Groups: independent severity (dNBR terciles) and fire order (1, 2, 3+).  Log-rank tests, numbers at risk.
Usage: python 29_KM_recovery.py [patches_B2.csv] [outdir]"""
import sys, os, csv, math
import numpy as np
SRC = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\User25\Desktop\VEGETATION est\Robustness_review\POOLED\patches_B2.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\User25\Desktop\VEGETATION est\KM_recovery"
THR = 0.90
KS = [1, 2, 3, 4, 5]


def f(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def spell(vals):
    """vals: ratios at k=1..5 (nan if not observed). -> (time, event) among dip patches or None."""
    if np.isnan(vals[0]) or vals[0] >= THR:
        return None
    last = max(i for i in range(5) if not np.isnan(vals[i])) + 1
    for i in range(0, 4):
        if not np.isnan(vals[i]) and not np.isnan(vals[i + 1]) and vals[i] >= THR and vals[i + 1] >= THR:
            return i + 1, 1
    return last, 0


def km(t, e, grid=KS):
    S, lo, hi, atrisk, s, var = [], [], [], [], 1.0, 0.0
    for k in grid:
        n = int(np.sum(t >= k))
        d = int(np.sum((t == k) & (e == 1)))
        atrisk.append(n)
        if n > 0 and d > 0:
            s *= 1 - d / n
            if n > d:
                var += d / (n * (n - d))
        S.append(s)
        se = s * math.sqrt(var) if var > 0 else 0.0
        lo.append(max(0.0, s - 1.96 * se))
        hi.append(min(1.0, s + 1.96 * se))
    return np.array(S), np.array(lo), np.array(hi), atrisk


def logrank(groups):
    """groups: list of (t, e).  Chi-square with G-1 df."""
    from scipy.stats import chi2
    G = len(groups)
    T = np.concatenate([g[0] for g in groups]); E = np.concatenate([g[1] for g in groups]); L = np.concatenate([[i] * len(g[0]) for i, g in enumerate(groups)])
    O = np.zeros(G); Ex = np.zeros(G); V = np.zeros((G, G))
    for k in sorted(set(T[E == 1])):
        at = T >= k
        n = at.sum(); d = ((T == k) & (E == 1)).sum()
        nj = np.array([(at & (L == j)).sum() for j in range(G)]); dj = np.array([((T == k) & (E == 1) & (L == j)).sum() for j in range(G)])
        O += dj; Ex += d * nj / n
        if n > 1:
            c = d * (n - d) / (n - 1) / n ** 2
            V += c * (np.diag(nj * n) - np.outer(nj, nj))
    Vr = V[:-1, :-1]; z = (O - Ex)[:-1]
    try:
        stat = float(z @ np.linalg.solve(Vr, z))
    except Exception:
        return np.nan, np.nan
    return stat, float(chi2.sf(stat, G - 1))


def terc(v):
    q = np.nanquantile(v, [1 / 3, 2 / 3])
    return np.digitize(v, q)


def main():
    rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
    os.makedirs(OUT, exist_ok=True)
    out = []
    res = {}
    for idx in ("NBR", "NDVI"):
        T, E, SEV, ORD, YR = [], [], [], [], []
        for r in rows:
            sp = spell([f(r["%s_k%+d" % (idx, k)]) for k in KS])
            if sp is None:
                continue
            T.append(sp[0]); E.append(sp[1]); SEV.append(f(r["dNBR"])); ORD.append(r["order"]); YR.append(int(float(r["fire_year"])))
        T, E, SEV, ORD = map(np.array, (T, E, SEV, ORD))
        out.append("%s: dip patches (ratio < %.2f at +1): %d of %d; recovered within the observed window: %d" % (idx, THR, len(T), len(rows), E.sum()))
        gsets = {}
        ok = ~np.isnan(SEV)
        tt = np.full(len(T), -1)
        tt[ok] = terc(SEV[ok])
        gsets["severity"] = [("low dNBR", tt == 0), ("mid dNBR", tt == 1), ("high dNBR", tt == 2)]
        gsets["order"] = [("fire order 1", ORD == "n=1"), ("fire order 2", ORD == "n=2"), ("fire order 3+", ORD == "n=3+")]
        gsets["all"] = [("all dip patches", np.ones(len(T), bool))]
        for gname, groups in gsets.items():
            data = []
            out.append("  %s:" % gname)
            for lab, m in groups:
                S, lo, hi, ar = km(T[m], E[m])
                data.append((T[m], E[m]))
                med = next((k for k, s in zip(KS, S) if s <= 0.5), None)
                out.append("     %-16s n=%4d | recovered by +1..+5: %s | 95%% CI at +3 %.0f-%.0f%% | median time: %s | at risk %s" % (
                    lab, m.sum(), " ".join("%.0f%%" % (100 * (1 - s)) for s in S), 100 * (1 - hi[2]), 100 * (1 - lo[2]), ("+%d yr" % med) if med else ">5 yr", ar))
                res[(idx, gname, lab)] = (S, lo, hi, ar, int(m.sum()))
            if len(groups) > 1:
                st, p = logrank(data)
                out.append("     log-rank chi2=%.2f, p=%.3g (patch-level; ignores clustering within fire events)" % (st, p))
                res[(idx, gname, "p")] = p
    open(os.path.join(OUT, "KM_report.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))
    figure(res, OUT)


def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pal = ["#56B4E9", "#E69F00", "#B2182B"]   # light -> dark by increasing severity / order
    for idx, tag in (("NBR", "fig4_km_NBR.png"), ("NDVI", "figS_km_NDVI.png")):
        fig = plt.figure(figsize=(10, 5.2))
        gs = fig.add_gridspec(2, 2, height_ratios=[4, 1.1], hspace=0.12, wspace=0.18)
        for c, (gname, labs, title) in enumerate((("severity", ["low dNBR", "mid dNBR", "high dNBR"], "Independent severity (dNBR terciles)"), ("order", ["fire order 1", "fire order 2", "fire order 3+"], "Fire order"))):
            ax = fig.add_subplot(gs[0, c])
            axt = fig.add_subplot(gs[1, c])
            for i, lab in enumerate(labs):
                S, lo, hi, ar, n = res[(idx, gname, lab)]
                x = [0] + KS
                y = [0] + [1 - s for s in S]
                ax.step(x, y, where="post", color=pal[i], lw=2, label="%s (n=%d)" % (lab, n))
                ax.fill_between(x, [0] + [1 - h for h in hi], [0] + [1 - l for l in lo], step="post", color=pal[i], alpha=0.15, lw=0)
                for j, k in enumerate(KS):
                    axt.text(k, 2 - i, str(ar[j]), ha="center", va="center", fontsize=8, color="black")
                axt.text(0.55, 2 - i, lab, ha="right", va="center", fontsize=8, color=pal[i] if i < 2 else pal[i])
            ax.set_ylim(0, 1.0); ax.set_xlim(0, 5.2)
            ax.set_xticks(KS); ax.set_xticklabels([])
            ax.set_ylabel("Share of dip patches recovered" if c == 0 else "")
            if c == 1:
                ax.set_yticklabels([])
            p = res.get((idx, gname, "p"))
            ax.set_title("%s%s" % (title, "" if p is None else "   (log-rank p = %.2g)" % p), fontsize=10)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
            ax.spines[["top", "right"]].set_visible(False)
            axt.set_xlim(0, 5.2); axt.set_ylim(-0.6, 2.6)
            axt.set_yticks([]); axt.set_xticks(KS)
            axt.set_xticklabels(["+%d" % k for k in KS], fontsize=9)
            axt.set_xlabel("Years after fire  |  numbers at risk", fontsize=9)
            for sp in ("top", "right", "left"):
                axt.spines[sp].set_visible(False)
        fig.suptitle("Recovery of dip patches, %s ratio to pre-fire baseline" % idx, fontsize=11, y=0.99)
        fig.savefig(os.path.join(out, tag), dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
