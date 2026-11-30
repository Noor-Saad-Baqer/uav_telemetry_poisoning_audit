# -*- coding: utf-8 -*-
"""R1.7 (IJIES 20268083) -- does the detection / defence picture survive block- or
flight-aware loss scoring?

Problem: consecutive Rung-5 windows overlap 96 % (50 samples, stride 2), so the
out-of-bag (OOB) trees that score window i were almost certainly grown on its
overlapping neighbours i-1, i+1, ...  Here the per-window loss is instead
CROSS-FITTED on groups that share no raw sample with the scored window:

  scheme "block"  : each training flight is cut into contiguous blocks of B=50 window
                    positions (100 samples, 20 s); blocks are dealt round-robin to K=5
                    folds (adjacent blocks -> different folds); when fold k is scored, every
                    window of another fold whose start lies within 24 positions (= shares
                    >= 1 raw sample) of a fold-k window of the same flight is PURGED from the
                    fitting set.  Zero overlapping (scored, fitting) pairs is asserted.
  scheme "block25": the same with B=25 positions (sensitivity to the block length).
  scheme "flight" : GroupKFold(5) with groups = training flight (whole flights held out;
                    different flights never share samples).

For fold k an RF with the victim's settings (200 trees, sklearn defaults, bootstrap,
random_state = run seed, n_jobs=2) is fit on the fitting set and scores the held-out
windows: loss = -log(clip(p_y, 1e-12)).  These losses replace the OOB losses in
loss_based and in loss_deviation (the ORIGINAL detectors.loss_deviation code is called
on them).  k-NN consistency is re-scored with neighbours restricted to the same fitting
set (k = 20; no self, no overlapping window, other blocks / other flights only).
spectral / activation_cluster do not use losses and are unchanged (reproduced only).

Defences: filtered_retrain / relabel_retrain are run through the ORIGINAL
defenses.py code; only the suspicion score is swapped (a registered detector that
returns loss_deviation of the cross-fitted losses).  none / trimmed_agg do not depend
on the score and are reproduced only.

Reproduction: every OOB-based number (detection AUC of all 5 detectors, defence
balacc / spoof_recall / asr of all 4 defences, clean RF baseline) is recomputed through
the original code path and asserted equal to the published CSVs.

Outputs -> results/cases/poison_w50/revision1/r17_*.csv / .json ; cache -> revision1/_cache_r17
"""
import os, sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r1_common import CFG, P, OUT, SP, NC, load_reference_sets  # noqa: E402
import attacks as A      # noqa: E402
import detectors as D    # noqa: E402
import defenses as F     # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.model_selection import GroupKFold       # noqa: E402
from sklearn.neighbors import NearestNeighbors       # noqa: E402

RES = CFG.RESULTS_DIR
CACHE = os.path.join(OUT, "_cache_r17")
os.makedirs(CACHE, exist_ok=True)
SEEDS = CFG.SEEDS[:3]
RATES = [0.10, 0.20, 0.30]
ATTACKS = CFG.ATTACKS
DETS = CFG.DETECTORS
DAMAGING = ["targeted_flip", "backdoor"]
DEFS = ["none", "filtered_retrain", "relabel_retrain", "trimmed_agg"]
SCHEMES = ["block", "block25", "flight"]        # block25 = sensitivity to the block length
K = 5
BLEN = {"block": 50, "block25": 25}              # block length in window positions
OVL = (CFG.WINDOW - 1) // CFG.STRIDE             # 24: |pos_i - pos_j| <= 24 <=> share a sample
TOL = 1e-12
if os.environ.get("R17_SMOKE") == "1":          # quick check on one cell (cache entries stay valid)
    ATTACKS, RATES, SEEDS = ["targeted_flip"], [0.20], [0]
    DAMAGING = ["targeted_flip"]

# ------------------------------------------------------------------ data + metadata
R = load_reference_sets(verbose=True)
kb = R["kept"].iloc[R["sel"]].reset_index(drop=True)
X = R["X"][R["sel"]]
y = kb.label.values.astype("int64")
groups = kb.airframe.values
flights = kb.flight.values
pos = kb.pos.values.astype(int)
X0, y0, g0, f0, _ = P.build_dataset(verbose=False)
assert np.array_equal(X0, X) and np.array_equal(y0, y) and np.array_equal(f0, flights)
FOLDS = P.folds(groups, flights)
assert [f[0] for f in FOLDS] == CFG.TEST_AIRFRAMES

pub_det = pd.read_csv(os.path.join(RES, "p3_detection.csv"))
pub_def = pd.read_csv(os.path.join(RES, "p3_defense.csv"))
pub_cln = pd.read_csv(os.path.join(RES, "p3_clean_baseline.csv"))
pub_cln = pub_cln[pub_cln.model == "rf"]

_FC = {}


def fold_data(fi):
    if fi not in _FC:
        _, tr, te = FOLDS[fi]
        sc = P.fit_scaler(X[tr])
        _FC[fi] = (P.apply_scaler(sc, X[tr]), y[tr], P.apply_scaler(sc, X[te]), y[te], tr)
    return _FC[fi]


# ------------------------------------------------------------------ grouping schemes
def fold_ids(scheme, fl, ps):
    n = len(fl)
    fid = np.empty(n, dtype=int)
    if scheme == "flight":
        for k, (_, te) in enumerate(GroupKFold(n_splits=K).split(np.zeros(n), groups=fl)):
            fid[te] = k
        return fid
    for j, f in enumerate(sorted(np.unique(fl))):
        idx = np.where(fl == f)[0]
        blk = ps[idx] // BLEN[scheme]
        ub = np.unique(blk)
        fid[idx] = (np.searchsorted(ub, blk) + j) % K
    return fid


def fit_set(held, fl, ps, purge):
    ok = ~held
    if not purge:
        return ok
    for f in np.unique(fl[held]):
        m = fl == f
        hp = np.sort(ps[m & held])
        cand = np.where(m & ~held)[0]
        p = ps[cand]
        j = np.searchsorted(hp, p)
        d = np.full(len(p), np.inf)
        L = j - 1 >= 0
        d[L] = p[L] - hp[j[L] - 1]
        Rr = j < len(hp)
        d[Rr] = np.minimum(d[Rr], hp[j[Rr]] - p[Rr])
        ok[cand[d <= OVL]] = False
    return ok


def n_overlap_pairs(held, fit, fl, ps):
    c = 0
    for f in np.unique(fl[held]):
        hp = np.sort(ps[(fl == f) & held]); fp = ps[(fl == f) & fit]
        lo = np.searchsorted(hp, fp - OVL, "left"); hi = np.searchsorted(hp, fp + OVL, "right")
        c += int((hi - lo).sum())
    return c


def crossfit(Xp, yp, fl, ps, scheme, seed):
    n = len(yp)
    fid = fold_ids(scheme, fl, ps)
    Ls = np.empty(n); kn = np.empty(n)
    purged = 0; fit_sizes = []
    for k in range(K):
        held = fid == k
        if not held.any():
            continue
        fit = fit_set(held, fl, ps, purge=scheme.startswith("block"))
        assert n_overlap_pairs(held, fit, fl, ps) == 0
        purged += int((~held).sum() - fit.sum()); fit_sizes.append(int(fit.sum()))
        rf = RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=seed, bootstrap=True)
        rf.fit(np.ascontiguousarray(Xp[fit], dtype=np.float32), yp[fit])
        pr = rf.predict_proba(np.ascontiguousarray(Xp[held], dtype=np.float32))
        full = np.zeros((held.sum(), NC))
        for j, c in enumerate(rf.classes_):
            full[:, int(c)] = pr[:, j]
        Ls[held] = -np.log(np.clip(full[np.arange(held.sum()), yp[held]], 1e-12, None))
        kk = min(CFG.KNN_K, int(fit.sum()))
        _, idx = NearestNeighbors(n_neighbors=kk).fit(Xp[fit]).kneighbors(Xp[held])
        kn[held] = (yp[fit][idx] != yp[held][:, None]).mean(1)
    return Ls, kn, dict(purged=purged, fit_min=min(fit_sizes), fit_max=max(fit_sizes))


class _Fixed:
    """stand-in model: lets the ORIGINAL detectors.loss_deviation run on given losses."""
    def __init__(self, L): self.L = L
    def sample_loss(self, X, y): return self.L


def dev_score(Xp, yp, L):
    return D.loss_deviation(Xp, yp, model=_Fixed(L))


_SWAP = {}


def _swapped(X_, y_, model=None, seed=0):
    assert X_ is _SWAP["X"] and len(y_) == len(_SWAP["s"])
    return _SWAP["s"]


D.DETECTORS["_r17_swapped"] = _swapped


def run_defense(dfs, Xp, yp, s, Xte, yte, atk, score=None):
    if score is None:
        pred = F.defend(dfs, Xp, yp, seed=s)
    else:
        _SWAP["X"], _SWAP["s"] = Xp, score
        pred = F.defend(dfs, Xp, yp, seed=s, detector="_r17_swapped")
    out = P.evaluate(yte, pred(Xte))
    out["asr"] = A.backdoor_asr(pred, Xte, yte) if atk == "backdoor" else float("nan")
    return out


# ------------------------------------------------------------------ overlap diagnostic
diag = []
for fi, (fname, tr, _) in enumerate(FOLDS):
    fl, ps, yy = flights[tr], pos[tr], y[tr]
    nb = np.zeros(len(tr), int)
    for f in np.unique(fl):
        m = np.where(fl == f)[0]; p = np.sort(ps[m]); q = ps[m]
        nb[m] = np.searchsorted(p, q + OVL, "right") - np.searchsorted(p, q - OVL, "left") - 1
    for c in range(NC):
        diag.append(dict(fold=fname, cls=CFG.CLASSES[c], n=int((yy == c).sum()),
                         median_overlapping_neighbours=float(np.median(nb[yy == c])),
                         frac_with_any_overlapping_neighbour=float((nb[yy == c] > 0).mean())))
    for sch in SCHEMES:
        fid = fold_ids(sch, fl, ps)
        diag.append(dict(fold=fname, cls=f"[{sch}] fold sizes",
                         n=int(len(tr)), median_overlapping_neighbours=float("nan"),
                         frac_with_any_overlapping_neighbour=float("nan"),
                         note=";".join(str(int((fid == k).sum())) for k in range(K))))
pd.DataFrame(diag).to_csv(os.path.join(OUT, "r17_overlap_diagnostic.csv"), index=False)

# ------------------------------------------------------------------ clean baseline (repro)
cln = []
for fi, (fname, _, _) in enumerate(FOLDS):
    Xtr, ytr, Xte, yte, _ = fold_data(fi)
    for s in SEEDS:
        r = P.evaluate(yte, P.fit_predict("rf", Xtr, ytr, Xte, seed=s))
        pr = pub_cln[(pub_cln.fold == fname) & (pub_cln.seed == s)].iloc[0]
        for k in ("balacc", "spoof_recall"):
            assert abs(r[k] - pr[k]) <= TOL, (fname, s, k, r[k], pr[k])
        cln.append(dict(fold=fname, seed=s, **r))
CLN = pd.DataFrame(cln)
print(f">> clean RF baseline reproduced: BA {CLN.balacc.mean():.4f} SR {CLN.spoof_recall.mean():.4f}", flush=True)

# ------------------------------------------------------------------ main loop
det_rows, def_rows, info_rows = [], [], []
maxdiff = {"detection": 0.0, "defense": 0.0}
t0 = time.time(); job = 0
njobs = len(ATTACKS) * len(RATES) * len(FOLDS) * len(SEEDS)
for atk in ATTACKS:
    for rate in RATES:
        for fi, (fname, _, _) in enumerate(FOLDS):
            for s in SEEDS:
                job += 1
                cp = os.path.join(CACHE, f"v2_{atk}_{rate:.2f}_{fname}_{s}.json")
                if os.path.exists(cp):
                    with open(cp, encoding="utf-8") as fh:
                        J = json.load(fh)
                else:
                    Xtr, ytr, Xte, yte, tr = fold_data(fi)
                    Xp, yp, mask = A.poison(atk, Xtr, ytr, rate, seed=s)
                    fl, ps = flights[tr], pos[tr]
                    J = {"det": {}, "def": {}, "info": {}}
                    # ---- original OOB path, all detectors
                    victim, _ = P.train_victim(Xp, yp, seed=s)
                    for det in DETS:
                        try:
                            J["det"][f"oob|{det}"] = D.detection_auc(D.detect(det, Xp, yp, model=victim, seed=s), mask)
                        except Exception:
                            J["det"][f"oob|{det}"] = float("nan")
                    L_oob = P.per_sample_loss(victim, Xp, yp)
                    J["info"]["oob_nan_rows"] = int(np.isnan(victim._oob).any(1).sum())
                    J["info"]["oob|med_loss_poison"] = float(np.median(L_oob[mask])) if mask.any() else float("nan")
                    J["info"]["oob|med_loss_clean"] = float(np.median(L_oob[~mask]))
                    J["info"]["oob|med_loss_clean_spoof"] = float(np.median(L_oob[~mask & (yp == SP)]))
                    # ---- cross-fitted schemes
                    scores = {}
                    for sch in SCHEMES:
                        Ls, kn, inf = crossfit(Xp, yp, fl, ps, sch, s)
                        scores[sch] = dev_score(Xp, yp, Ls)
                        J["det"][f"{sch}|loss_based"] = D.detection_auc(Ls, mask)
                        J["det"][f"{sch}|loss_deviation"] = D.detection_auc(scores[sch], mask)
                        J["det"][f"{sch}|knn_consistency"] = D.detection_auc(kn, mask)
                        J["info"][sch] = inf
                        J["info"][f"{sch}|med_loss_poison"] = float(np.median(Ls[mask])) if mask.any() else float("nan")
                        J["info"][f"{sch}|med_loss_clean"] = float(np.median(Ls[~mask]))
                        J["info"][f"{sch}|med_loss_clean_spoof"] = float(np.median(Ls[~mask & (yp == SP)]))
                        J["info"][f"{sch}|spearman_vs_oob"] = float(pd.Series(Ls).corr(pd.Series(L_oob), method="spearman"))
                        # top-25 % overlap between the two loss_deviation rankings
                        so = dev_score(Xp, yp, L_oob)
                        q = int(round(0.25 * len(yp)))
                        J["info"][f"{sch}|top25_jaccard_vs_oob"] = float(
                            len(set(np.argsort(-so)[:q]) & set(np.argsort(-scores[sch])[:q])) /
                            len(set(np.argsort(-so)[:q]) | set(np.argsort(-scores[sch])[:q])))
                    # ---- defences
                    if atk in DAMAGING:
                        for dfs in DEFS:
                            J["def"][f"oob|{dfs}"] = run_defense(dfs, Xp, yp, s, Xte, yte, atk)
                        for sch in SCHEMES:
                            for dfs in ("filtered_retrain", "relabel_retrain"):
                                J["def"][f"{sch}|{dfs}"] = run_defense(dfs, Xp, yp, s, Xte, yte, atk, scores[sch])
                    with open(cp + ".tmp", "w", encoding="utf-8") as fh:
                        json.dump(J, fh)
                    os.replace(cp + ".tmp", cp)
                # ---- assertions vs published
                for det in DETS:
                    a = J["det"][f"oob|{det}"]
                    pr = pub_det[(pub_det.attack == atk) & np.isclose(pub_det.rate, rate) &
                                 (pub_det.fold == fname) & (pub_det.seed == s) & (pub_det.detector == det)]
                    assert len(pr) == 1
                    pa = pr.auc.iloc[0]
                    assert (np.isnan(a) and np.isnan(pa)) or abs(a - pa) <= TOL, (atk, rate, fname, s, det, a, pa)
                    if not np.isnan(a):
                        maxdiff["detection"] = max(maxdiff["detection"], abs(a - pa))
                for key, a in J["det"].items():
                    sch, det = key.split("|")
                    det_rows.append(dict(attack=atk, rate=rate, fold=fname, seed=s, scheme=sch, detector=det, auc=a))
                for key, r in J["def"].items():
                    sch, dfs = key.split("|")
                    if sch == "oob":
                        pr = pub_def[(pub_def.attack == atk) & np.isclose(pub_def.rate, rate) & (pub_def.defense == dfs)
                                     & (pub_def.fold == fname) & (pub_def.seed == s)].iloc[0]
                        for k in ("balacc", "spoof_recall", "asr"):
                            if not (np.isnan(r[k]) and np.isnan(pr[k])):
                                assert abs(r[k] - pr[k]) <= TOL, (atk, rate, dfs, fname, s, k, r[k], pr[k])
                                maxdiff["defense"] = max(maxdiff["defense"], abs(r[k] - pr[k]))
                    def_rows.append(dict(attack=atk, rate=rate, fold=fname, seed=s, scheme=sch, defense=dfs, **r))
                info_rows.append(dict(attack=atk, rate=rate, fold=fname, seed=s,
                                      **{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in J["info"].items()}))
                if job % 6 == 0 or job == njobs:
                    print(f"   [{job}/{njobs}] {atk} {rate:.2f} {fname} s{s}  {time.time() - t0:.0f}s", flush=True)

print(">> ALL OOB numbers reproduced (max |diff|):", maxdiff, flush=True)
DET = pd.DataFrame(det_rows); DEF = pd.DataFrame(def_rows); INF = pd.DataFrame(info_rows)

# recovery, Eq.(3): rec = (b_def - b_none)/(b_clean - b_none), clipped [0,1], per run, mean of 12
cb = CLN.set_index(["fold", "seed"])
none = DEF[DEF.defense == "none"].set_index(["attack", "rate", "fold", "seed"])
for met, col in (("balacc", "rec_ba"), ("spoof_recall", "rec_sr")):
    vals = []
    for _, r in DEF.iterrows():
        bn = none.loc[(r.attack, r.rate, r.fold, r.seed), met]
        bc = cb.loc[(r.fold, r.seed), met]
        den = bc - bn
        vals.append(float(np.clip((r[met] - bn) / den, 0, 1)) if den > 0 else float("nan"))
    DEF[col] = vals
DET.to_csv(os.path.join(OUT, "r17_detection_runs.csv"), index=False)
DEF.to_csv(os.path.join(OUT, "r17_defense_runs.csv"), index=False)
INF.to_csv(os.path.join(OUT, "r17_scoring_info_runs.csv"), index=False)


def mrange(df, val, keys):
    f = df.groupby(keys + ["fold"])[val].mean().reset_index()
    g = f.groupby(keys)[val]
    return pd.DataFrame({"mean": df.groupby(keys)[val].mean(), "fold_min": g.min(), "fold_max": g.max(),
                         "n_folds_gt_0.5": f.assign(gt=f[val] > 0.5).groupby(keys).gt.sum()})


ds = mrange(DET, "auc", ["attack", "rate", "detector", "scheme"]).reset_index()
ds.to_csv(os.path.join(OUT, "r17_detection_summary.csv"), index=False)
dd = []
for met in ("spoof_recall", "balacc", "asr", "rec_ba", "rec_sr"):
    t = mrange(DEF, met, ["attack", "rate", "defense", "scheme"]).reset_index().drop(columns="n_folds_gt_0.5")
    t.insert(4, "metric", met); dd.append(t)
pd.concat(dd).to_csv(os.path.join(OUT, "r17_defense_summary.csv"), index=False)

# ---- direction + ranking consistency per airframe (seed-averaged within fold)
cons = []
fm = DET.groupby(["attack", "rate", "detector", "scheme", "fold"]).auc.mean()
for atk in ATTACKS:
    for rate in RATES:
        for det in ("loss_based", "loss_deviation", "knn_consistency"):
            o = fm.loc[(atk, rate, det, "oob")]
            for sch in SCHEMES:
                b = fm.loc[(atk, rate, det, sch)]
                cons.append(dict(kind="direction", attack=atk, rate=rate, item=det, scheme=sch,
                                 n_folds_same_side_as_oob=int(((b > 0.5) == (o > 0.5)).sum()),
                                 n_folds_block_gt_oob=int((b > o).sum()),
                                 mean_oob=float(o.mean()), mean_scheme=float(b.mean())))
fd = DEF.groupby(["attack", "rate", "defense", "scheme", "fold"])[["spoof_recall", "balacc", "asr"]].mean()
for atk in DAMAGING:
    for rate in RATES:
        tri = fd.loc[(atk, rate, "trimmed_agg", "oob")]
        non = fd.loc[(atk, rate, "none", "oob")]
        for sch in ["oob"] + SCHEMES:
            fil = fd.loc[(atk, rate, "filtered_retrain", sch)]
            rel = fd.loc[(atk, rate, "relabel_retrain", sch)]
            for met in ("spoof_recall", "balacc"):
                cons.append(dict(kind="ranking", attack=atk, rate=rate, item=met, scheme=sch,
                                 filt_gt_trim=int((fil[met] > tri[met]).sum()),
                                 relab_gt_trim=int((rel[met] > tri[met]).sum()),
                                 filt_gt_relab=int((fil[met] > rel[met]).sum()),
                                 filt_gt_none=int((fil[met] > non[met]).sum()),
                                 relab_gt_none=int((rel[met] > non[met]).sum()),
                                 max_abs_filt_minus_relab=float((fil[met] - rel[met]).abs().max())))
            if atk == "backdoor":
                cons.append(dict(kind="bsr", attack=atk, rate=rate, item="asr", scheme=sch,
                                 filt_bsr_min=float(fil["asr"].min()), relab_bsr_min=float(rel["asr"].min()),
                                 trim_bsr_min=float(tri["asr"].min())))
pd.DataFrame(cons).to_csv(os.path.join(OUT, "r17_consistency_per_airframe.csv"), index=False)
with open(os.path.join(OUT, "r17_summary.json"), "w") as fh:
    json.dump(dict(reproduction="all OOB detection AUCs (5 detectors x 4 attacks x 3 rates x 12 runs), "
                                "all defence balacc/spoof_recall/asr (4 defences x 2 attacks x 3 rates x 12) "
                                "and the clean RF baseline equal the published CSVs",
                   max_abs_diff=maxdiff, K=K, block_positions=BLEN, purge_positions=OVL,
                   clean_rf=dict(balacc=float(CLN.balacc.mean()), spoof_recall=float(CLN.spoof_recall.mean()))),
              fh, indent=2)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(ds[ds.detector.isin(["loss_based", "loss_deviation", "knn_consistency"])].round(3).to_string())
print(pd.concat(dd).round(3).to_string())
print(pd.DataFrame(cons).to_string())
print(f"done in {time.time() - t0:.0f}s")
