# -*- coding: utf-8 -*-
# =====================================================================
#  R2.3 -- fixed-orientation / two-sided loss detectors at attack-agnostic
#          operating points (IJIES 20268083)
# ---------------------------------------------------------------------
#  Loss L = -log(clip(p_y, 1e-12)) from the RF's out-of-bag probabilities on the
#  (poisoned) training partition (poison_core.RFVictim.sample_loss; identical to the
#  path used by detectors.loss_deviation and filtered_retrain).
#  Per-class robust z:  z = (L - median_c) / (MAD_c + 1e-9), class = OBSERVED label.
#  Scores (orientation fixed in advance, never chosen with knowledge of the attack):
#     hi  = z          (one-sided: high loss suspicious)
#     lo  = -z         (one-sided: low loss suspicious)
#     two = |z|        (= detectors.loss_deviation exactly)
#  Operating points (neither uses the poison mask or the attack identity):
#     *_q25    fixed budget: flag score >= quantile(score, 0.75)  (= FILTER_Q rule of
#              filtered_retrain; ties at the cutoff are all flagged, as published)
#     *_c95    clean-calibrated: cutoff = 95th percentile of the same score computed on
#              the UNPOISONED training partition of the same fold and seed (clean OOB
#              losses, clean medians/MADs). This assumes a trusted clean reference of the
#              same distribution -- the most favourable calibration a defender could have.
#     tails_c95  two-sided with separate tails: flag z >= q97.5(z_clean) or
#              z <= q2.5(z_clean)  (5% nominal clean FPR split over both tails).
#     auto_c95   orientation picked from the data, not the attack: the tail (hi or lo)
#              whose exceedance share over its clean 97.5/2.5% cutoff is larger is chosen,
#              then flagged at that one-sided clean 95th-percentile cutoff.
#  Per run: TPR (share of poisoned windows flagged), FPR (share of clean windows
#  flagged), flagged share, AUC per score; for targeted_flip/backdoor the filtered
#  retrain (drop flagged, retrain RF, same seed; class guard as filtered_retrain).
#  Asserts: AUC(raw L) == p3_detection loss_based, AUC(two) == loss_deviation,
#           two_q25 retrain == p3_defense filtered_retrain (all rows).
#  Out: results/cases/poison_w50/revision1/r23_*.csv
# =====================================================================
import os, sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
STEP3 = os.path.dirname(HERE)
sys.path.insert(0, STEP3); sys.path.insert(0, os.path.join(STEP3, "experiments"))
import config as CFG          # noqa: E402
import poison_core as P       # noqa: E402
import attacks as A           # noqa: E402
import detectors as D         # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

RES = CFG.RESULTS_DIR
OUT = os.path.join(RES, "revision1")
CACHE = os.path.join(OUT, "_cache_r23")
os.makedirs(CACHE, exist_ok=True)
NC = CFG.NUM_CLASSES
SEEDS = CFG.SEEDS[:3]
RATES = [0.10, 0.20, 0.30]
ATTACKS = ["targeted_flip", "random_flip", "backdoor", "clean_label"]
RETRAIN_ATTACKS = ["targeted_flip", "backdoor"]
Q = CFG.FILTER_Q
AB = {"PX4-H480-SITL": "H480", "PX4-QUAD-HITL": "QUAD-HITL",
      "PX4-QUAD-SITL": "QUAD-SITL", "PX4-VTOL-SITL": "VTOL"}
RULES = ["hi_q25", "lo_q25", "two_q25", "hi_c95", "lo_c95", "two_c95", "tails_c95", "auto_c95"]

X, y, groups, flights, _ = P.build_dataset(verbose=False)
FOLDS = P.folds(groups, flights)
print(f">> X={X.shape} classes={np.bincount(y).tolist()} folds={[f[0] for f in FOLDS]} seeds={SEEDS}", flush=True)
_FC = {}


def fold_data(fi):
    if fi not in _FC:
        _, tr, te = FOLDS[fi]
        sc = P.fit_scaler(X[tr])
        _FC[fi] = (P.apply_scaler(sc, X[tr]), y[tr], P.apply_scaler(sc, X[te]), y[te])
    return _FC[fi]


def oob_loss(Xa, ya, seed):
    return D._losses(Xa, ya, model=None, seed=seed)           # same call as loss_deviation


def zscore(L, yo):
    z = np.zeros(len(yo))
    for c in np.unique(yo):
        m = np.where(yo == c)[0]
        if len(m) < 3:
            continue
        med = np.median(L[m]); mad = np.median(np.abs(L[m] - med)) + 1e-9
        z[m] = (L[m] - med) / mad
    return z


_CLEAN = {}


def clean_ref(fi, s):
    if (fi, s) not in _CLEAN:
        Xtr, ytr, _, _ = fold_data(fi)
        Lc = oob_loss(Xtr, ytr, s)
        zc = zscore(Lc, ytr)
        _CLEAN[(fi, s)] = dict(
            hi=float(np.quantile(zc, 0.95)), lo=float(np.quantile(-zc, 0.95)),
            two=float(np.quantile(np.abs(zc), 0.95)),
            t_hi=float(np.quantile(zc, 0.975)), t_lo=float(np.quantile(zc, 0.025)),
            clean_zero_loss=float((Lc <= 1e-12).mean()),
            # achieved flagged share on the clean reference itself (ties can inflate it)
            ach_hi=float((zc >= np.quantile(zc, 0.95)).mean()),
            ach_lo=float((-zc >= np.quantile(-zc, 0.95)).mean()),
            ach_two=float((np.abs(zc) >= np.quantile(np.abs(zc), 0.95)).mean()),
            ach_tails=float(((zc >= np.quantile(zc, 0.975)) | (zc <= np.quantile(zc, 0.025))).mean()))
    return _CLEAN[(fi, s)]


def retrain_eval(Xp, yp, flag, s, Xte, yte, atk):
    keep = ~flag
    for c in np.unique(yp):                                   # guard copied from filtered_retrain
        if keep[yp == c].sum() < 2:
            keep[np.where(yp == c)[0][:2]] = True
    m, _ = P.train_victim(Xp[keep], yp[keep], seed=s)
    e = P.evaluate(yte, P.predict(m, Xte))
    e["asr"] = (A.backdoor_asr(lambda Z: P.predict(m, Z), Xte, yte) if atk == "backdoor" else float("nan"))
    e["n_train_kept"] = int(keep.sum())
    return e


def run_one(atk, rate, fi, s):
    Xtr, ytr, Xte, yte = fold_data(fi)
    Xp, yp, mask = A.poison(atk, Xtr, ytr, rate, seed=s)
    L = oob_loss(Xp, yp, s)
    z = zscore(L, yp)
    sc = {"hi": z, "lo": -z, "two": np.abs(z)}
    cr = clean_ref(fi, s)
    flags = {}
    for k in ["hi", "lo", "two"]:
        flags[f"{k}_q25"] = sc[k] >= np.quantile(sc[k], 1.0 - Q)
        flags[f"{k}_c95"] = sc[k] >= cr[k]
    flags["tails_c95"] = (z >= cr["t_hi"]) | (z <= cr["t_lo"])
    ex_hi = float((z >= cr["t_hi"]).mean()); ex_lo = float((z <= cr["t_lo"]).mean())
    pick = "hi" if ex_hi >= ex_lo else "lo"
    flags["auto_c95"] = flags[f"{pick}_c95"]
    out = {"n_poison": int(mask.sum()), "n": int(len(yp)),
           "auc_raw_loss": float(roc_auc_score(mask, L)),
           "auc_hi": float(roc_auc_score(mask, z)), "auc_lo": float(roc_auc_score(mask, -z)),
           "auc_two": float(roc_auc_score(mask, np.abs(z))),
           "auto_pick": pick, "exceed_hi": ex_hi, "exceed_lo": ex_lo,
           "poison_zero_loss": float((L[mask] <= 1e-12).mean()),
           "cleanwin_zero_loss": float((L[~mask] <= 1e-12).mean()),
           "poison_L_median": float(np.median(L[mask])), "cleanwin_L_median": float(np.median(L[~mask])),
           "clean_ref_zero_loss": cr["clean_zero_loss"],
           "clean_ref_achieved": {k: cr[f"ach_{k}"] for k in ["hi", "lo", "two", "tails"]}}
    per = {}
    for r, f in flags.items():
        d = {"flagged_share": float(f.mean()), "tpr": float(f[mask].mean()), "fpr": float(f[~mask].mean()),
             "n_flag_poison": int((f & mask).sum()), "n_flag_clean": int((f & ~mask).sum())}
        for c in range(NC):  # clean windows flagged, by true class (who pays the FPR)
            mc = (~mask) & (ytr == c)
            d[f"fpr_true{c}"] = float(f[mc].mean()) if mc.any() else float("nan")
        if atk in RETRAIN_ATTACKS:
            d.update(retrain_eval(Xp, yp, f, s, Xte, yte, atk))
        per[r] = d
    out["rules"] = per
    return out


def cached_run(atk, rate, fi, s):
    fp = os.path.join(CACHE, f"{atk}_{rate:.2f}_{FOLDS[fi][0]}_{s}.json")
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as fh:
            return json.load(fh)
    o = run_one(atk, rate, fi, s)
    with open(fp + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(o, fh)
    os.replace(fp + ".tmp", fp)
    return o


t0 = time.time()
runs, rows = [], []
for atk in ATTACKS:
    for rate in RATES:
        for fi, (fname, _, _) in enumerate(FOLDS):
            for s in SEEDS:
                o = cached_run(atk, rate, fi, s)
                base = {"attack": atk, "rate": rate, "fold": fname, "airframe": AB[fname], "seed": s}
                runs.append({**base, **{k: (json.dumps(v) if isinstance(v, dict) else v)
                                        for k, v in o.items() if k != "rules"}})
                for r, d in o["rules"].items():
                    rows.append({**base, "rule": r, **d})
        print(f"   {atk:14s} rate={rate:.2f} done ({time.time() - t0:.0f}s)", flush=True)
R = pd.DataFrame(rows); RUNS = pd.DataFrame(runs)

# ---------------- reproduction asserts ----------------
det = pd.read_csv(os.path.join(RES, "p3_detection.csv")).set_index(["attack", "rate", "fold", "seed", "detector"])
key = list(zip(RUNS.attack, RUNS.rate, RUNS.fold, RUNS.seed))
d_lb = max(abs(a - det.loc[k + ("loss_based",), "auc"]) for a, k in zip(RUNS.auc_raw_loss, key))
d_ld = max(abs(a - det.loc[k + ("loss_deviation",), "auc"]) for a, k in zip(RUNS.auc_two, key))
print(f"\n>> reproduction (144 runs): max|AUC raw L - p3_detection loss_based| = {d_lb:.2e}; "
      f"max|AUC two - loss_deviation| = {d_ld:.2e}")
assert d_lb < 1e-12 and d_ld < 1e-12, "detector AUCs do not reproduce p3_detection.csv"
pdf = pd.read_csv(os.path.join(RES, "p3_defense.csv"))
pf = pdf[pdf.defense == "filtered_retrain"].set_index(["attack", "rate", "fold", "seed"])
mine = R[(R.rule == "two_q25") & R.attack.isin(RETRAIN_ATTACKS)].set_index(["attack", "rate", "fold", "seed"])
assert len(mine) == 72
d_fr = max(float((mine[c] - pf.loc[mine.index, c]).abs().max()) for c in ["balacc", "macro_f1", "spoof_recall"])
bd = mine.index.get_level_values("attack") == "backdoor"
d_as = float((mine.asr[bd] - pf.loc[mine.index[bd], "asr"]).abs().max())
print(f">> reproduction (72 runs): max|two_q25 retrain - p3_defense filtered_retrain| = {d_fr:.2e}; BSR {d_as:.2e}")
assert d_fr < 1e-12 and d_as < 1e-12, "two_q25 retrain does not reproduce filtered_retrain"

# ---------------- summaries ----------------
none = pdf[pdf.defense == "none"].set_index(["attack", "rate", "fold", "seed"])
cb = pd.read_csv(os.path.join(RES, "p3_clean_baseline.csv")); cb = cb[cb.model == "rf"].set_index(["fold", "seed"])
rr = R[R.attack.isin(RETRAIN_ATTACKS)].copy()
for met in ["balacc", "spoof_recall"]:
    bn = np.array([none.loc[(a, r, f, s), met] for a, r, f, s in zip(rr.attack, rr.rate, rr.fold, rr.seed)])
    bc = np.array([cb.loc[(f, s), met] for f, s in zip(rr.fold, rr.seed)])
    den = bc - bn
    rec = np.where(np.abs(den) > 1e-12, (rr[met].values - bn) / np.where(den == 0, np.nan, den), np.nan)
    rr[f"rec_{met}_raw"] = rec; rr[f"rec_{met}_clip"] = np.clip(rec, 0, 1); rr[f"none_{met}"] = bn
rr["none_bsr"] = [none.loc[(a, r, f, s), "asr"] for a, r, f, s in zip(rr.attack, rr.rate, rr.fold, rr.seed)]
R = pd.concat([R[~R.attack.isin(RETRAIN_ATTACKS)], rr], ignore_index=True)
R.to_csv(os.path.join(OUT, "r23_runs.csv"), index=False)
RUNS.to_csv(os.path.join(OUT, "r23_run_diagnostics.csv"), index=False)

MET = ["flagged_share", "tpr", "fpr", "fpr_true0", "fpr_true1", "fpr_true2", "balacc", "spoof_recall", "asr",
       "rec_balacc_clip", "rec_balacc_raw", "rec_spoof_recall_clip", "rec_spoof_recall_raw", "n_train_kept"]
PA = R.groupby(["attack", "rate", "rule", "airframe"])[MET].mean().reset_index()
PA.to_csv(os.path.join(OUT, "r23_per_airframe.csv"), index=False)
g = PA.groupby(["attack", "rate", "rule"])
SUM = pd.concat([g[MET].mean(), g[MET].min().add_suffix("_afmin"), g[MET].max().add_suffix("_afmax")], axis=1).reset_index()
SUM.to_csv(os.path.join(OUT, "r23_summary.csv"), index=False)

DG = RUNS.groupby(["attack", "rate"]).agg(
    auc_raw=("auc_raw_loss", "mean"), auc_hi=("auc_hi", "mean"), auc_lo=("auc_lo", "mean"),
    auc_two=("auc_two", "mean"), auto_pick_hi=("auto_pick", lambda v: int((v == "hi").sum())),
    n=("seed", "size"), exceed_hi=("exceed_hi", "mean"), exceed_lo=("exceed_lo", "mean"),
    poison_zero_loss=("poison_zero_loss", "mean"), cleanwin_zero_loss=("cleanwin_zero_loss", "mean"),
    poison_L_med=("poison_L_median", "mean"), cleanwin_L_med=("cleanwin_L_median", "mean"),
    clean_ref_zero_loss=("clean_ref_zero_loss", "mean")).reset_index()
DG.to_csv(os.path.join(OUT, "r23_auc_orientation.csv"), index=False)
ach = pd.DataFrame([json.loads(v) for v in RUNS.clean_ref_achieved.drop_duplicates()]).describe().loc[["mean", "min", "max"]]

# consistency: each rule vs two_q25 per airframe (seed means)
cons = []
for (atk, rate), sub in PA.groupby(["attack", "rate"]):
    for m in ["tpr", "fpr", "spoof_recall", "asr", "balacc"]:
        piv = sub.pivot(index="airframe", columns="rule", values=m)
        if piv.isna().all().all():
            continue
        for r in RULES:
            if r == "two_q25":
                continue
            dlt = piv[r] - piv["two_q25"]
            cons.append({"attack": atk, "rate": rate, "metric": m, "rule": r, "d_mean": float(dlt.mean()),
                         "n_higher": int((dlt > 1e-12).sum()), "n_lower": int((dlt < -1e-12).sum())})
CONS = pd.DataFrame(cons); CONS.to_csv(os.path.join(OUT, "r23_consistency_vs_two_q25.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("\n== clean-reference achieved flagged share at the c95 cutoffs (12 fold x seed) ==")
print(ach.round(4).to_string())
print("\n== AUC by orientation and zero-loss shares ==")
print(DG.round(3).to_string(index=False))


def fm(r, m):
    return f"{r[m]:.3f}[{r[m + '_afmin']:.3f},{r[m + '_afmax']:.3f}]" if pd.notna(r[m]) else "-"


print("\n== operating points (mean over 4 airframes [min,max]) ==")
for _, r in SUM.iterrows():
    line = f" {r.attack:13s} {r.rate:.1f} {r.rule:10s} flag {r.flagged_share:.3f} TPR {fm(r, 'tpr')} FPR {fm(r, 'fpr')}"
    if r.attack in RETRAIN_ATTACKS:
        line += f" | BA {fm(r, 'balacc')} Rec {fm(r, 'spoof_recall')}"
        if r.attack == "backdoor":
            line += f" BSR {fm(r, 'asr')}"
        line += f" recRec {r.rec_spoof_recall_clip:.3f} raw {r.rec_spoof_recall_raw:.3f}"
    print(line)
print("\n== consistency vs two_q25 (airframes higher / lower of 4) ==")
print(CONS[CONS.metric.isin(["tpr", "fpr", "spoof_recall", "asr"])].round(4).to_string(index=False))
print(f"\n>> written r23_*.csv to {OUT} ({time.time() - t0:.0f}s)")
