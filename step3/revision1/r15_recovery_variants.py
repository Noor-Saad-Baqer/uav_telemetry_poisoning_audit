# -*- coding: utf-8 -*-
# =====================================================================
#  R1.5 — which aggregation of Eq. (3) reproduces the published ranges?
#  Eq. (3): rec = (b_def - b_none) / (b_clean - b_none), clipped to [0, 1].
#  No script in step3/ computes Eq. (3) (grep 'recover' finds none), so this
#  tries every plausible aggregation order against the published numbers:
#     filtering 0.980-0.995, relabel 0.968-0.995, trimmed 0.648-0.932 (BA, 10-30%)
#     own clean ref: 0.985-0.996, 0.984-0.994, trimmed 0.590-0.925
#  Reads only existing CSVs; writes nothing but stdout.
# =====================================================================
import os, sys, numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "cases", "poison_w50")

dfn = pd.read_csv(os.path.join(RES, "p3_defense.csv"))
cc = pd.read_csv(os.path.join(RES, "p3_defense_clean_control.csv"))
cb = pd.read_csv(os.path.join(RES, "p3_clean_baseline.csv"))
cb = cb[cb.model == "rf"]
tf = dfn[dfn.attack == "targeted_flip"]
K = ["fold", "seed"]


def rec(bd, bn, bc, clip):
    den = bc - bn
    r = (bd - bn) / den
    return r.clip(0, 1) if clip else r


def variants(metric, ref):
    out = {}
    for dv in ["filtered_retrain", "relabel_retrain", "trimmed_agg"]:
        for rate in [0.1, 0.2, 0.3]:
            n = tf[(tf.defense == "none") & (tf.rate == rate)].set_index(K)[metric]
            d = tf[(tf.defense == dv) & (tf.rate == rate)].set_index(K)[metric]
            if ref == "undef":
                c = cb.set_index(K)[metric]
            else:
                c = cc[cc.defense == dv].set_index(K)[metric]
            c = c.loc[n.index]; d = d.loc[n.index]
            # A: per run, clip, mean over 12 runs
            A = rec(d, n, c, True).mean()
            A0 = rec(d, n, c, False).mean()
            # B: per fold (seeds averaged), clip, mean over 4 folds
            g = lambda s: s.groupby(level="fold").mean()
            B = rec(g(d), g(n), g(c), True).mean()
            B0 = rec(g(d), g(n), g(c), False).mean()
            # C: grand means then ratio
            C = (d.mean() - n.mean()) / (c.mean() - n.mean())
            out[(dv, rate)] = dict(A_run_clip=A, A_run_noclip=A0, B_fold_clip=B,
                                   B_fold_noclip=B0, C_grand=C)
    return pd.DataFrame(out).T


for metric in ["balacc", "spoof_recall"]:
    for ref in ["undef", "own"]:
        v = variants(metric, ref)
        print(f"\n===== {metric} | reference = {ref}")
        print(v.round(4).to_string())
        print("  ranges over rates 10-30%:")
        for dv in ["filtered_retrain", "relabel_retrain", "trimmed_agg"]:
            s = v.loc[dv]
            print("   ", dv, {c: f"{s[c].min():.3f}-{s[c].max():.3f}" for c in s.columns})
