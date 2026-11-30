# -*- coding: utf-8 -*-
"""R2.2 -- summarize the GRU poisoning/detection/recovery run next to the Random Forest (same folds, seeds,
poisoned windows). Aggregation as in the paper: seed means per airframe, then mean over the 4 airframes with
the range across airframes in brackets; detection direction counted per run.
Out: results/cases/poison_w50/revision1/r22_summary.md (+ r22_summary_*.csv)
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config as CFG

RES = CFG.RESULTS_DIR; OUT = os.path.join(RES, "revision1")
g_run = pd.read_csv(os.path.join(OUT, "r22_gru_runs.csv"))
g_det = pd.read_csv(os.path.join(OUT, "r22_gru_detection.csv"))
rf_dmg = pd.read_csv(os.path.join(RES, "p3_damage_curve.csv"))
rf_det = pd.read_csv(os.path.join(RES, "p3_detection.csv"))
rf_def = pd.read_csv(os.path.join(RES, "p3_defense.csv"))
rf_cc = pd.read_csv(os.path.join(RES, "p3_defense_clean_control.csv"))

ATT = ["targeted_flip", "random_flip", "backdoor", "clean_label"]
RATES = [0.1, 0.2, 0.3]
DETS = ["loss_based", "loss_deviation", "knn_consistency", "activation_cluster", "spectral"]
DEFS = ["filtered_retrain", "relabel_retrain", "trimmed_agg"]
lines = []


def agg(df, col):
    """seed mean per airframe -> mean [min, max] over airframes, plus n runs."""
    a = df.groupby("fold")[col].mean()
    return a.mean(), a.min(), a.max(), len(df)


def fmt(t, k=3):
    m, lo, hi, n = t
    return f"{m:.{k}f} [{lo:.{k}f}, {hi:.{k}f}]" if n else "n/a"


# ---------------- completeness
lines.append("# GRU vs Random Forest (R2.2)\n")
exp_runs = 12 * 4 + 2 * 3 * 12 * 4 + 2 * 3 * 12
lines.append(f"GRU run rows: {len(g_run)} of {exp_runs} expected; detection rows: {len(g_det)} of {4*3*12*5}.\n")

# ---------------- clean baselines
gc = g_run[(g_run.attack == "clean") & (g_run.defense == "none")]
rc = rf_dmg[(rf_dmg.rate == 0.0) & (rf_dmg.attack == "random_flip")]
rcc = rf_cc[rf_cc.defense == "none"]
lines.append("## Clean baseline (rate 0)\n")
lines.append("| Model | Balanced accuracy | GPS Spoofing recall | Clean-model BSR |\n|---|---|---|---|")
lines.append(f"| GRU | {fmt(agg(gc,'balacc'))} | {fmt(agg(gc,'spoof_recall'))} | {fmt(agg(gc,'bsr'))} |")
lines.append(f"| RF | {fmt(agg(rc,'balacc'))} | {fmt(agg(rc,'spoof_recall'))} | {fmt(agg(rcc,'trigger_bsr'))} |\n")

# ---------------- damage
lines.append("## Damage (no defense): GPS Spoofing recall; balanced accuracy; BSR for the backdoor\n")
lines.append("| Attack | Rate | GRU recall | RF recall | GRU BA | RF BA | GRU BSR | RF BSR |\n|---|---|---|---|---|---|---|---|")
for a in ATT:
    for r in RATES:
        g = g_run[(g_run.attack == a) & (np.isclose(g_run.rate, r)) & (g_run.defense == "none")]
        f = rf_dmg[(rf_dmg.attack == a) & (np.isclose(rf_dmg.rate, r))]
        gb = fmt(agg(g, "bsr")) if a == "backdoor" else "–"
        fb = fmt(agg(f, "asr")) if a == "backdoor" else "–"
        lines.append(f"| {a} | {r:.1f} | {fmt(agg(g,'spoof_recall'))} | {fmt(agg(f,'spoof_recall'))} | "
                     f"{fmt(agg(g,'balacc'))} | {fmt(agg(f,'balacc'))} | {gb} | {fb} |")
lines.append("")

# ---------------- detection
lines.append("## Poison detection: ROC-AUC mean over runs, and runs above 0.5 (direction)\n")
lines.append("| Attack | Detector | GRU AUC | GRU runs > 0.5 | RF AUC | RF runs > 0.5 |\n|---|---|---|---|---|---|")
rows = []
for a in ATT:
    for dt in DETS:
        g = g_det[(g_det.attack == a) & (g_det.detector == dt) & (g_det.rate.isin(RATES))].auc.dropna()
        f = rf_det[(rf_det.attack == a) & (rf_det.detector == dt) & (rf_det.rate.isin(RATES))].auc.dropna()
        lines.append(f"| {a} | {dt} | {g.mean():.3f} | {(g > .5).sum()}/{len(g)} | {f.mean():.3f} | "
                     f"{(f > .5).sum()}/{len(f)} |")
        rows.append({"attack": a, "detector": dt, "gru_auc": g.mean(), "gru_gt05": (g > .5).sum(),
                     "gru_n": len(g), "rf_auc": f.mean(), "rf_gt05": (f > .5).sum(), "rf_n": len(f)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "r22_summary_detection.csv"), index=False)
lines.append("")
# reversal test per detector: above 0.5 under both flips in every run and below under backdoor (or reverse)
lines.append("### Does each signal reverse between label flipping and the backdoor in every run?\n")
for dt in DETS:
    for name, src in (("GRU", g_det), ("RF", rf_det)):
        s = src[(src.detector == dt) & (src.rate.isin(RATES))]
        fl = s[s.attack.isin(["targeted_flip", "random_flip"])].auc
        bd = s[s.attack == "backdoor"].auc
        rev = ((fl > .5).all() and (bd < .5).all()) or ((fl < .5).all() and (bd > .5).all())
        lines.append(f"- {name} {dt}: flips > 0.5 in {(fl > .5).sum()}/{len(fl)}, backdoor > 0.5 in "
                     f"{(bd > .5).sum()}/{len(bd)} -> {'reverses in every run' if rev else 'does NOT reverse in every run'}")
lines.append("")

# ---------------- recovery (Eq. 3 per run, clipped then averaged; and unclipped)
lines.append("## Recovery under targeted flipping, and backdoor BSR under each defense\n")


def recovery(src, metric, a, r, d, ref_clean):
    rows_ = []
    for (fo, s), grp in src[(src.attack == a) & np.isclose(src.rate, r)].groupby(["fold", "seed"]):
        none = grp[grp.defense == "none"][metric]
        de = grp[grp.defense == d][metric]
        c = ref_clean.get((fo, s))
        if none.empty or de.empty or c is None:
            continue
        den = c - none.iloc[0]
        if den <= 0:
            continue
        raw = (de.iloc[0] - none.iloc[0]) / den
        rows_.append((raw, min(max(raw, 0), 1)))
    if not rows_:
        return "n/a"
    rr = np.array(rows_)
    return f"{rr[:,1].mean():.3f} (unclipped {rr[:,0].mean():.3f}, n={len(rr)})"


gclean = {(r.fold, r.seed): r for r in gc.itertuples()}
rfclean = {(r.fold, r.seed): r for r in rc.itertuples()}
rf_all = pd.concat([rf_def, rf_dmg.assign(defense="none")[rf_dmg.columns.tolist() + []]], ignore_index=True)
rf_all = rf_def  # p3_defense already carries its own 'none' rows
lines.append("| Metric | Rate | Defense | GRU recovery | RF recovery |\n|---|---|---|---|---|")
for metric in ("balacc", "spoof_recall"):
    gref = {k: getattr(v, metric) for k, v in gclean.items()}
    fref = {k: getattr(v, metric) for k, v in rfclean.items()}
    for r in RATES:
        for d in DEFS:
            lines.append(f"| {metric} | {r:.1f} | {d} | {recovery(g_run, metric, 'targeted_flip', r, d, gref)} | "
                         f"{recovery(rf_def, metric, 'targeted_flip', r, d, fref)} |")
lines.append("")
lines.append("| Rate | Defense | GRU backdoor BSR | RF backdoor BSR |\n|---|---|---|---|")
for r in RATES:
    for d in ["none"] + DEFS:
        g = g_run[(g_run.attack == "backdoor") & np.isclose(g_run.rate, r) & (g_run.defense == d)]
        f = rf_def[(rf_def.attack == "backdoor") & np.isclose(rf_def.rate, r) & (rf_def.defense == d)]
        lines.append(f"| {r:.1f} | {d} | {fmt(agg(g,'bsr'))} | {fmt(agg(f,'asr'))} |")
lines.append("")

# ---------------- clean-data control
lines.append("## Clean-data control: defense minus no defense (seed mean per airframe; mean [min, max])\n")
lines.append("| Defense | GRU ΔBA | GRU Δrecall | GRU BSR | RF ΔBA | RF Δrecall | RF BSR |\n|---|---|---|---|---|---|---|")
for d in DEFS:
    gd = g_run[(g_run.attack == "clean") & (g_run.defense == d)].set_index(["fold", "seed"])
    gn = gc.set_index(["fold", "seed"])
    fd = rf_cc[rf_cc.defense == d].set_index(["fold", "seed"])
    fn_ = rcc.set_index(["fold", "seed"])
    out = []
    for D, N, bcol in ((gd, gn, "bsr"), (fd, fn_, "trigger_bsr")):
        j = D.join(N, rsuffix="_n", how="inner").reset_index()
        j["dba"] = j.balacc - j.balacc_n; j["drec"] = j.spoof_recall - j.spoof_recall_n
        out += [fmt(agg(j, "dba")), fmt(agg(j, "drec")), fmt(agg(j, bcol))]
    lines.append(f"| {d} | " + " | ".join(out) + " |")

open(os.path.join(OUT, "r22_summary.md"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
