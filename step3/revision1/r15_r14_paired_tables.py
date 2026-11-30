# -*- coding: utf-8 -*-
# =====================================================================
#  R1.5 / R1.4 — paired per-airframe tables, Eq. (3) clipping audit,
#  bracket definitions, and the poisoning-rate grid of every outcome.
#  Reads existing CSVs only (results/cases/poison_w50/); writes to
#  results/cases/poison_w50/revision1/.
#
#  Eq. (3) as published: no script in step3/ computes it. The published
#  ranges (filter 0.980-0.995, relabel 0.968-0.995, trimmed 0.648-0.932;
#  own-reference 0.985-0.996 / 0.984-0.994 / 0.590-0.925) are reproduced
#  exactly ONLY by: recovery per run (fold x seed) -> clip to [0,1] ->
#  mean over the 12 runs (see r15_recovery_variants.py). That recipe is
#  used here as "published"; the alternatives are reported next to it.
# =====================================================================
import os, sys, numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "cases", "poison_w50")
OUT = os.path.join(RES, "revision1")
os.makedirs(OUT, exist_ok=True)
K = ["fold", "seed"]
DEFS = ["filtered_retrain", "relabel_retrain", "trimmed_agg"]
SHORT = {"H480": "PX4-H480-SITL", "QHITL": "PX4-QUAD-HITL", "QSITL": "PX4-QUAD-SITL", "VTOL": "PX4-VTOL-SITL"}
AB = {v: k for k, v in SHORT.items()}

dfn = pd.read_csv(os.path.join(RES, "p3_defense.csv"))
cc = pd.read_csv(os.path.join(RES, "p3_defense_clean_control.csv"))
cb = pd.read_csv(os.path.join(RES, "p3_clean_baseline.csv")); cb = cb[cb.model == "rf"]
dc = pd.read_csv(os.path.join(RES, "p3_damage_curve.csv"))
det = pd.read_csv(os.path.join(RES, "p3_detection.csv"))
tp = pd.read_csv(os.path.join(RES, "p3_trigger_placement.csv"))
pe = pd.read_csv(os.path.join(RES, "p3_prevalence_eval.csv"))

# ---------------------------------------------------------------------
print("=" * 100); print("A. Clean-data control (rate 0): per airframe, seeds averaged")
fa = cc.groupby(["defense", "fold"])[["balacc", "spoof_recall", "trigger_bsr"]].mean()
rowsA = []
for dv in DEFS:
    for f in SHORT.values():
        n, d = fa.loc[("none", f)], fa.loc[(dv, f)]
        rowsA.append({"defense": dv, "airframe": AB[f], "ba_none": n.balacc, "ba_def": d.balacc,
                      "d_ba": d.balacc - n.balacc, "rec_none": n.spoof_recall, "rec_def": d.spoof_recall,
                      "d_rec": d.spoof_recall - n.spoof_recall, "bsr_none": n.trigger_bsr,
                      "bsr_def": d.trigger_bsr})
A = pd.DataFrame(rowsA)
A.to_csv(os.path.join(OUT, "r15_clean_control_paired.csv"), index=False)
print(A.round(3).to_string(index=False))
print("\n  summary (mean over airframes of paired differences; #airframes higher / lower / equal):")
for dv in DEFS:
    s = A[A.defense == dv]
    print(f"   {dv:17s} dBA={s.d_ba.mean():+.4f} (higher {int((s.d_ba > 0).sum())}, lower {int((s.d_ba < 0).sum())})"
          f"   dRec={s.d_rec.mean():+.4f} (higher {int((s.d_rec > 0).sum())}, lower {int((s.d_rec < 0).sum())},"
          f" equal {int((s.d_rec == 0).sum())})   range dBA [{s.d_ba.min():+.3f},{s.d_ba.max():+.3f}]"
          f" dRec [{s.d_rec.min():+.3f},{s.d_rec.max():+.3f}]")
# per-run sign counts too
runs = cc.set_index(["defense"] + K)
for dv in DEFS:
    dd = runs.loc[dv][["balacc", "spoof_recall"]] - runs.loc["none"][["balacc", "spoof_recall"]]
    print(f"   per-run (12) {dv:17s} BA higher {int((dd.balacc > 0).sum())}/lower {int((dd.balacc < 0).sum())};"
          f" recall higher {int((dd.spoof_recall > 0).sum())}/lower {int((dd.spoof_recall < 0).sum())}/"
          f"equal {int((dd.spoof_recall == 0).sum())}")

# ---------------------------------------------------------------------
print("\n" + "=" * 100); print("B. Targeted flip 10/20/30%: Eq. (3) per airframe (seeds averaged)")
tf = dfn[dfn.attack == "targeted_flip"]
rowsB, runrows = [], []
for metric, mname in (("balacc", "BA"), ("spoof_recall", "recall")):
    for ref in ("undefended", "own"):
        for dv in DEFS:
            for rate in (0.1, 0.2, 0.3):
                n = tf[(tf.defense == "none") & (tf.rate == rate)].set_index(K)[metric]
                d = tf[(tf.defense == dv) & (tf.rate == rate)].set_index(K)[metric].loc[n.index]
                c = (cb.set_index(K)[metric] if ref == "undefended"
                     else cc[cc.defense == dv].set_index(K)[metric]).loc[n.index]
                den = c - n
                r = (d - n) / den
                rc = r.clip(0, 1)
                for (f, s) in n.index:
                    runrows.append({"metric": mname, "reference": ref, "defense": dv, "rate": rate,
                                    "airframe": AB[f], "seed": s, "b_clean": c[(f, s)], "b_none": n[(f, s)],
                                    "b_def": d[(f, s)], "denominator": den[(f, s)],
                                    "recovery_unclipped": r[(f, s)], "recovery_clipped": rc[(f, s)]})
                for f in SHORT.values():
                    sl = (slice(None),)
                    cf, nf, df_ = c.xs(f).mean(), n.xs(f).mean(), d.xs(f).mean()
                    rowsB.append({"metric": mname, "reference": ref, "defense": dv, "rate": rate,
                                  "airframe": AB[f], "b_clean": cf, "b_none": nf, "b_def": df_,
                                  "def_minus_clean": df_ - cf,
                                  "rec_unclipped_on_means": (df_ - nf) / (cf - nf),
                                  "rec_unclipped_mean_runs": r.xs(f).mean(),
                                  "rec_clipped_mean_runs": rc.xs(f).mean(),
                                  "n_runs_clipped": int(((r.xs(f) > 1) | (r.xs(f) < 0)).sum())})
B = pd.DataFrame(rowsB); R = pd.DataFrame(runrows)
B.to_csv(os.path.join(OUT, "r15_recovery_per_airframe.csv"), index=False)
R.to_csv(os.path.join(OUT, "r15_recovery_per_run.csv"), index=False)
show = B[B.reference == "undefended"]
print(show.drop(columns="reference").round(3).to_string(index=False))

print("\n  Published aggregation (per-run clip, mean of 12) vs unclipped, per rate:")
summ = (R.groupby(["metric", "reference", "defense", "rate"])
        .agg(rec_clipped=("recovery_clipped", "mean"), rec_unclipped=("recovery_unclipped", "mean"),
             n_runs=("recovery_clipped", "size"),
             n_gt1=("recovery_unclipped", lambda x: int((x > 1).sum())),
             n_lt0=("recovery_unclipped", lambda x: int((x < 0).sum())),
             n_den_le0=("denominator", lambda x: int((x <= 0).sum())),
             n_nan=("recovery_unclipped", lambda x: int(x.isna().sum())),
             min_den=("denominator", "min")).reset_index())
# grand-mean (ratio of means) and mean of fold-level unclipped, for comparison
gm = (R.groupby(["metric", "reference", "defense", "rate"])
      .apply(lambda g: (g.b_def.mean() - g.b_none.mean()) / (g.b_clean.mean() - g.b_none.mean()))
      .rename("rec_ratio_of_means").reset_index())
summ = summ.merge(gm)
summ.to_csv(os.path.join(OUT, "r15_recovery_summary.csv"), index=False)
print(summ.round(3).to_string(index=False))
tot = summ.groupby(["metric", "reference"])[["n_runs", "n_gt1", "n_lt0", "n_den_le0", "n_nan"]].sum()
print("\n  clipping totals:\n", tot.to_string())

print("\n  20% targeted flip recall, mean ± SD across airframes (seed-averaged):")
for dv in ["none"] + DEFS:
    v = tf[(tf.rate == 0.2) & (tf.defense == dv)].groupby("fold").spoof_recall.mean()
    print(f"   {dv:17s} {v.mean():.3f} ± {v.std(ddof=1):.3f}  per airframe {v.round(3).to_dict()}")

# ---------------------------------------------------------------------
print("\n" + "=" * 100); print("C. Bracket definitions")
pf = pe.groupby(["arm", "fold"])[["recall", "precision", "pr_auc", "false_alarms_per_hour", "bal_acc"]].mean()
for arm in pe.arm.unique():
    g = pf.loc[arm]
    print("  Table 3 arm", repr(arm), "prev", round(pe[pe.arm == arm].prevalence.iloc[0], 4))
    for c in g.columns:
        runs_ = pe[pe.arm == arm][c]
        print(f"     {c:22s} mean {g[c].mean():.3f}  fold-range [{g[c].min():.3f}, {g[c].max():.3f}]"
              f"  run-range [{runs_.min():.3f}, {runs_.max():.3f}]")

clean = dc[dc.rate == 0.0].set_index(["attack"] + K).balacc
rsl_rows = []
for atk in ("targeted_flip", "backdoor"):
    for rate in sorted(dc.rate.unique()):
        if rate == 0: continue
        s = dc[(dc.attack == atk) & (dc.rate == rate)].set_index(K)
        bc = clean.loc[atk].loc[s.index]
        rsl = (bc - s.balacc) / (bc - 1 / 3)
        rc = rsl.clip(0, 1)
        f_clip = rc.groupby(level="fold").mean()
        f_raw = rsl.groupby(level="fold").mean()
        # alternative: on seed-averaged balanced accuracies
        bcf = bc.groupby(level="fold").mean(); bpf = s.balacc.groupby(level="fold").mean()
        f_on_means = ((bcf - bpf) / (bcf - 1 / 3))
        rsl_rows.append({"attack": atk, "rate": rate, "rsl_clip_run_mean": rc.mean(),
                         "fold_range_clip": f"[{f_clip.min():.3f}, {f_clip.max():.3f}]",
                         "rsl_unclipped_mean": rsl.mean(),
                         "fold_range_unclipped": f"[{f_raw.min():.3f}, {f_raw.max():.3f}]",
                         "rsl_on_fold_means": f_on_means.clip(0, 1).mean(),
                         "fold_range_on_means": f"[{f_on_means.min():.3f}, {f_on_means.max():.3f}]",
                         "n_runs_clipped": int(((rsl < 0) | (rsl > 1)).sum()),
                         "run_range": f"[{rc.min():.3f}, {rc.max():.3f}]",
                         "bsr_mean": s.asr.mean() if atk == "backdoor" else np.nan,
                         "bsr_min_run": s.asr.min() if atk == "backdoor" else np.nan})
RS = pd.DataFrame(rsl_rows)
RS.to_csv(os.path.join(OUT, "r15_table5_rsl_brackets.csv"), index=False)
print("\n  Table 5 RSL candidates:\n", RS.round(3).to_string(index=False))
cbsr = cc[cc.defense == "none"].groupby("fold").trigger_bsr.mean()
print(f"  clean-model BSR (p3_defense_clean_control none) {cbsr.mean():.3f} fold-range "
      f"[{cbsr.min():.3f}, {cbsr.max():.3f}]")
b0 = dc[(dc.attack == "backdoor") & (dc.rate == 0)].asr
print(f"  damage-curve backdoor rate 0 asr: n_nonnull={b0.notna().sum()} mean={b0.mean()}")
tp0 = tp[(tp.placement == "original") & (tp.rate == 0)].groupby("fold").bsr.mean()
print(f"  trigger_placement original rate 0 bsr {tp0.mean():.3f}")

# ---------------------------------------------------------------------
print("\n" + "=" * 100); print("D. Rate grid per outcome")
def rates(df, q=None, col=None):
    x = df if q is None else df.query(q)
    if col is not None:
        x = x[x[col].notna()]
    return sorted(x.rate.unique().tolist())
print("  damage curve (recall/BA/RSL), per attack:", {a: rates(dc, f"attack=='{a}'") for a in dc.attack.unique()})
print("  damage curve backdoor asr non-null rates:", rates(dc, "attack=='backdoor'", "asr"))
bd = dc[dc.attack == "backdoor"].groupby("rate").asr.agg(["mean", "min", "max", "count"])
print("  backdoor BSR by rate (damage curve, 12 runs):\n", bd.to_string())
print("  defense CSV:", {a: rates(dfn, f"attack=='{a}'") for a in dfn.attack.unique()})
bdd = dfn[dfn.attack == "backdoor"].groupby(["defense", "rate"]).asr.agg(["mean", "min"])
print("  backdoor BSR under defenses:\n", bdd.to_string())
print("  detection:", {a: rates(det, f"attack=='{a}'") for a in det.attack.unique()})
print("  trigger placement:", {p: rates(tp, f"placement=='{p}'") for p in tp.placement.unique()})
tpb = tp[tp.rate > 0].groupby("placement").bsr.agg(["min", "count"])
print("  trigger placement BSR (rates>0):\n", tpb.to_string())
print("  clean-label sweep / targeted sweep rates:",
      sorted(pd.read_csv(os.path.join(RES, "p3_clean_label_sweep.csv")).rate.unique().tolist()),
      sorted(pd.read_csv(os.path.join(RES, "p3_targeted_sweep.csv")).rate.unique().tolist()))

# ---------------------------------------------------------------------
print("\n" + "=" * 100); print("E. Detection reversal (p3_detection.csv) and trigger placement exceptions")
rev = []
for t in det.detector.unique():
    row = {"detector": t}
    for a in det.attack.unique():
        x = det[(det.detector == t) & (det.attack == a)].auc
        row[a] = f"{int((x > .5).sum())}/{len(x)} >0.5 (mean {x.mean():.3f})"
    rev.append(row)
print(pd.DataFrame(rev).to_string(index=False))
cols = [c for c in tp.columns if c.startswith("auc_")]
t1 = tp[tp.rate > 0]
for c in cols:
    print(f"  placement {c:24s} >0.5 in {int((t1[c] > .5).sum())}/{t1[c].notna().sum()}")
ex = t1[t1.auc_activation_cluster <= .5][["placement", "rate", "fold", "seed", "auc_activation_cluster", "bsr"]]
print("  activation-cluster exceptions:\n", ex.to_string(index=False))
ex.to_csv(os.path.join(OUT, "r14_activation_cluster_exceptions.csv"), index=False)
