# -*- coding: utf-8 -*-
# =====================================================================
#  R1.8 -- transductive vs inductive trimmed aggregation (IJIES 20268083)
# ---------------------------------------------------------------------
#  Published trimmed_agg (experiments/defenses.py:52-82): 5 random shards of the
#  poisoned training partition, one RF per shard; at prediction time the model that
#  disagrees most with the 5-model majority ON THE BATCH BEING PREDICTED is dropped,
#  then a 4-model majority vote whose ties go to argmax(bincount) = lowest class
#  index = Normal (the attacker's target class).
#
#  Variants (same folds, seeds, poison realisations, shard permutation):
#   a_trans          published rule (drop chosen on the predicted batch). MUST
#                    reproduce p3_defense.csv / p3_defense_clean_control.csv (asserted).
#   d_trans_neutral  same 4 models as a_trans, ties broken by the mean predicted
#                    probability of the tied models (neutral tie rule).
#   c_untrim5        all 5 published shard models, plain majority. NOTE 5 votes over 3
#                    classes CAN tie (2-2-1); published tie rule (lowest index) here.
#   c_untrim5_neutral all 5, neutral tie rule.
#   b_ind            inductive: a validation subset is held out of the (poisoned)
#                    training partition; the 5 shard models are trained on the rest
#                    (shard i = published shard i minus validation/purged rows); the model
#                    to drop is chosen ONCE by disagreement on the validation set, then the
#                    fixed 4 predict every test batch. Published tie rule.
#   b_ind_neutral    same 4 models, neutral tie rule.
#   b_ind_untrim5    the 5 inductive models untrimmed (controls for the ~28% data loss).
#   b_trans_on_ind   the 5 inductive models with the PUBLISHED transductive drop (chosen on
#                    the predicted batch) -> b_ind vs this isolates the drop-selection rule.
#   b_trans_on_ind_neutral  same, neutral tie rule.
#
#  Validation design (stated): within each training flight, for each OBSERVED label
#  (the possibly-poisoned label the defender sees), the last 20% (round, >=1 when the
#  label has >=2 windows) of that label's windows in time order are validation. Every
#  other window of the same flight whose raw-sample span [start, end] overlaps any
#  validation window is purged (used neither for fitting nor validation), so no fitting
#  window shares a single sample with a validation window. Spans come from
#  revision1/r1_1_window_manifest.csv, asserted aligned with the cached dataset.
#
#  Out: results/cases/poison_w50/revision1/r18_*.csv  (+ r18_trim_inductive.log via tee)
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
import defenses as F          # noqa: E402

RES = CFG.RESULTS_DIR
OUT = os.path.join(RES, "revision1")
CACHE = os.path.join(OUT, "_cache_r18v2")
os.makedirs(CACHE, exist_ok=True)
NC = CFG.NUM_CLASSES
SEEDS = CFG.SEEDS[:3]
RATES = [0.0, 0.10, 0.20, 0.30]
ATTACKS = ["targeted_flip", "backdoor"]
VAL_FRAC = 0.20
N_SHARDS = 5
AB = {"PX4-H480-SITL": "H480", "PX4-QUAD-HITL": "QUAD-HITL",
      "PX4-QUAD-SITL": "QUAD-SITL", "PX4-VTOL-SITL": "VTOL"}
VARIANTS = ["a_trans", "d_trans_neutral", "c_untrim5", "c_untrim5_neutral",
            "b_ind", "b_ind_neutral", "b_ind_untrim5", "b_trans_on_ind", "b_trans_on_ind_neutral"]

# ---------------- data, folds, spans ----------------
X, y, groups, flights, _ = P.build_dataset(verbose=False)
FOLDS = P.folds(groups, flights)
man = pd.read_csv(os.path.join(OUT, "r1_1_window_manifest.csv"))
man = man[(man.status == "kept") & (man.in_balanced)].reset_index(drop=True)
assert len(man) == len(y), (len(man), len(y))
assert np.array_equal(man.flight.values.astype(str), flights.astype(str)), "manifest flights misaligned"
assert np.array_equal(man.label.values.astype(int), y.astype(int)), "manifest labels misaligned"
START = man.start.values.astype(np.int64); END = man.end.values.astype(np.int64)
print(f">> X={X.shape} classes={np.bincount(y).tolist()} folds={[f[0] for f in FOLDS]} seeds={SEEDS}")
print(">> manifest spans aligned with cached dataset (flight + label arrays identical)", flush=True)

_FC = {}


def fold_data(fi):
    if fi not in _FC:
        _, tr, te = FOLDS[fi]
        sc = P.fit_scaler(X[tr])
        _FC[fi] = (P.apply_scaler(sc, X[tr]), y[tr], P.apply_scaler(sc, X[te]), y[te], tr)
    return _FC[fi]


def val_split(tr_idx, yobs):
    """returns (fit_mask, val_mask, purge_mask) over the training partition."""
    fl = flights[tr_idx]; st = START[tr_idx]; en = END[tr_idx]
    n = len(tr_idx)
    val = np.zeros(n, bool)
    for f in np.unique(fl):
        for c in np.unique(yobs[fl == f]):
            ii = np.where((fl == f) & (yobs == c))[0]
            ii = ii[np.argsort(st[ii], kind="stable")]
            k = int(round(VAL_FRAC * len(ii)))
            if len(ii) >= 2:
                k = max(1, k)
            if k:
                val[ii[len(ii) - k:]] = True
    purge = np.zeros(n, bool)
    for f in np.unique(fl):
        vi = np.where((fl == f) & val)[0]
        if len(vi) == 0:
            continue
        oi = np.where((fl == f) & ~val)[0]
        # overlap of [st,en] with any validation span
        vs, ve = st[vi], en[vi]
        ov = (st[oi][:, None] <= ve[None, :]) & (en[oi][:, None] >= vs[None, :])
        purge[oi[ov.any(1)]] = True
    fit = ~val & ~purge
    return fit, val, purge


def train_shards(Xp, yp, seed, subset=None):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(yp))                    # identical to defenses.trimmed_agg
    if subset is not None:
        idx = idx[subset[idx]]                        # shard i = published shard i minus held-out rows
    shards = np.array_split(idx, N_SHARDS)
    models, used = [], []
    for sh in shards:
        if len(np.unique(yp[sh])) < 2:
            continue
        m, _ = P.train_victim(Xp[sh], yp[sh], seed=seed)
        models.append(m); used.append(sh)
    assert len(models) == N_SHARDS, "a shard was skipped -- published ndrop logic would differ"
    return models, used


def votes_probs(models, Z):
    Z = np.ascontiguousarray(Z, dtype=np.float32)
    V = np.stack([P.predict(m, Z) for m in models]).astype(int)                 # (M, n)
    Pr = np.stack([m._to_full(m.rf.predict_proba(Z)) for m in models])          # (M, n, NC)
    return V, Pr


def counts_of(V):
    return np.stack([(V == c).sum(0) for c in range(NC)], 1)                     # (n, NC)


def published_drop(V):
    """exact replica of trimmed_agg's drop step: returns kept model indices."""
    maj = np.apply_along_axis(lambda v: np.bincount(v, minlength=NC).argmax(), 0, V)
    disagree = (V != maj[None, :]).mean(1)
    ndrop = int(round(CFG.TRIM_FRAC * len(V)))
    assert 0 < ndrop < len(V) - 1
    return np.argsort(disagree)[:len(V) - ndrop], disagree


def vote(V, Pr, rule):
    C = counts_of(V)
    if rule == "published":
        return np.apply_along_axis(lambda v: np.bincount(v, minlength=NC).argmax(), 0, V), C
    mx = C.max(1)
    tied = C == mx[:, None]
    # mean probability over the models whose vote is one of the tied classes
    w = tied[np.arange(V.shape[1])[None, :], V]                                  # (M, n) bool
    mp = (Pr * w[:, :, None]).sum(0) / np.maximum(w.sum(0), 1)[:, None]           # (n, NC)
    sc = np.where(tied, mp, -np.inf)
    return sc.argmax(1), C


def tie_stats(C, pred, prefix):
    s = np.sort(C, 1)
    tie = s[:, -1] == s[:, -2]
    return {f"{prefix}_tie_n": int(tie.sum()), f"{prefix}_n": int(len(tie)),
            f"{prefix}_tie_to_normal": int((tie & (pred == 0)).sum()),
            f"{prefix}_tie_involves_normal": int((tie & (C[:, 0] == s[:, -1])).sum())}


def run_one(atk, rate, fi, s):
    Xtr, ytr, Xte, yte, tr_idx = fold_data(fi)
    Xp, yp, mask = A.poison(atk, Xtr, ytr, rate, seed=s)
    mt = yte != A.DST
    Ztr = A.apply_trigger(Xte[mt])
    out = {"n_poison": int(mask.sum())}

    # ---- published shards ----
    Mp, shp = train_shards(Xp, yp, s)
    pois_per_shard = [int(mask[sh].sum()) for sh in shp]
    out["poison_per_shard"] = pois_per_shard
    res = {v: {} for v in VARIANTS}
    for bname, Z, yt in [("test", Xte, yte), ("trig", Ztr, None)]:
        V, Pr = votes_probs(Mp, Z)
        keep, dis = published_drop(V)
        drop = int(np.setdiff1d(np.arange(N_SHARDS), keep)[0])
        out[f"trans_drop_{bname}"] = drop
        pa, C4 = vote(V[keep], Pr[keep], "published")
        pd_, _ = vote(V[keep], Pr[keep], "neutral")
        pc, C5 = vote(V, Pr, "published")
        pcn, _ = vote(V, Pr, "neutral")
        out.update(tie_stats(C4, pa, f"a_{bname}"))
        out.update(tie_stats(C5, pc, f"c_{bname}"))
        out[f"d_{bname}_changed_vs_a"] = int((pd_ != pa).sum())
        out[f"d_{bname}_tie_to_normal"] = int(((np.sort(C4, 1)[:, -1] == np.sort(C4, 1)[:, -2]) & (pd_ == 0)).sum())
        for v, p in [("a_trans", pa), ("d_trans_neutral", pd_), ("c_untrim5", pc), ("c_untrim5_neutral", pcn)]:
            res[v][bname] = p
    if fi == 0 and s == SEEDS[0] and rate in (0.0, 0.10):
        # direct check against the published implementation (same RNG, same models)
        pub = F.defend("trimmed_agg", Xp, yp, seed=s)
        assert np.array_equal(pub(Xte), res["a_trans"]["test"]), "replica differs from trimmed_agg (test)"
        assert np.array_equal(pub(Ztr), res["a_trans"]["trig"]), "replica differs from trimmed_agg (trig)"
        out["checked_vs_defenses_py"] = True

    # ---- inductive ----
    fit, val, purge = val_split(tr_idx, yp)
    out.update({"n_fit": int(fit.sum()), "n_val": int(val.sum()), "n_purge": int(purge.sum()),
                "val_poison": int((mask & val).sum()), "purge_poison": int((mask & purge).sum()),
                "val_classes_obs": np.bincount(yp[val], minlength=NC).tolist()})
    Mi, shi = train_shards(Xp, yp, s, subset=fit)
    out["ind_poison_per_shard"] = [int(mask[sh].sum()) for sh in shi]
    Vv, _ = votes_probs(Mi, Xp[val])
    keep_i, dis_i = published_drop(Vv)
    out["ind_drop"] = int(np.setdiff1d(np.arange(N_SHARDS), keep_i)[0])
    out["ind_val_disagree"] = [round(float(d), 5) for d in dis_i]
    for bname, Z in [("test", Xte), ("trig", Ztr)]:
        V, Pr = votes_probs(Mi, Z)
        pb, C4 = vote(V[keep_i], Pr[keep_i], "published")
        pbn, _ = vote(V[keep_i], Pr[keep_i], "neutral")
        pb5, _ = vote(V, Pr, "published")
        out.update(tie_stats(C4, pb, f"b_{bname}"))
        res["b_ind"][bname] = pb; res["b_ind_neutral"][bname] = pbn; res["b_ind_untrim5"][bname] = pb5
        # same inductive models, but the published transductive drop (chosen on this batch):
        # isolates the drop-selection rule from the ~28% training-data loss of the split
        keep_t, _ = published_drop(V)
        out[f"indmodels_trans_drop_{bname}"] = int(np.setdiff1d(np.arange(N_SHARDS), keep_t)[0])
        res["b_trans_on_ind"][bname] = vote(V[keep_t], Pr[keep_t], "published")[0]
        res["b_trans_on_ind_neutral"][bname] = vote(V[keep_t], Pr[keep_t], "neutral")[0]

    met = {}
    for v in VARIANTS:
        e = P.evaluate(yte, res[v]["test"])
        e["bsr"] = float((res[v]["trig"] == A.DST).mean())
        met[v] = e
    out["metrics"] = met
    return out


def cached_run(atk, rate, fi, s):
    fname = FOLDS[fi][0]
    fp = os.path.join(CACHE, f"{atk}_{rate:.2f}_{fname}_{s}.json")
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as f:
            return json.load(f)
    o = run_one(atk, rate, fi, s)
    with open(fp + ".tmp", "w", encoding="utf-8") as f:
        json.dump(o, f)
    os.replace(fp + ".tmp", fp)
    return o


# ---------------- main loop ----------------
t0 = time.time()
runs, rows = [], []
for atk in ATTACKS:
    for rate in RATES:
        if rate == 0.0 and atk != ATTACKS[0]:
            continue                                   # rate 0 is the same clean run for both attacks
        for fi, (fname, _, _) in enumerate(FOLDS):
            for s in SEEDS:
                o = cached_run(atk, rate, fi, s)
                a_lab = "none" if rate == 0.0 else atk
                base = {"attack": a_lab, "rate": rate, "fold": fname, "airframe": AB[fname], "seed": s}
                flat = {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in o.items() if k != "metrics"}
                runs.append({**base, **flat})
                for v, e in o["metrics"].items():
                    rows.append({**base, "variant": v, **e})
        print(f"   {atk:14s} rate={rate:.2f} done  ({time.time() - t0:.0f}s)", flush=True)
R = pd.DataFrame(rows)
RUNS = pd.DataFrame(runs)

# ---------------- reproduction asserts ----------------
pubd = pd.read_csv(os.path.join(RES, "p3_defense.csv"))
pubd = pubd[pubd.defense == "trimmed_agg"].set_index(["attack", "rate", "fold", "seed"])
mine = R[(R.variant == "a_trans") & (R.rate > 0)].set_index(["attack", "rate", "fold", "seed"])
assert len(mine) == 72
ref = pubd.loc[mine.index]
d1 = max(float((mine[c] - ref[c]).abs().max()) for c in ["balacc", "macro_f1", "spoof_recall"])
bd = mine.index.get_level_values("attack") == "backdoor"
d2 = float((mine.bsr[bd] - ref.asr[bd]).abs().max())
print(f"\n>> reproduction (rates 0.1-0.3, 72 runs): max|a_trans - p3_defense trimmed_agg| = {d1:.2e}; BSR {d2:.2e}")
assert d1 < 1e-12 and d2 < 1e-12, "a_trans does not reproduce p3_defense.csv"
cc = pd.read_csv(os.path.join(RES, "p3_defense_clean_control.csv"))
cct = cc[cc.defense == "trimmed_agg"].set_index(["fold", "seed"])
m0 = R[(R.variant == "a_trans") & (R.rate == 0)].set_index(["fold", "seed"])
d3 = max(float((m0[c] - cct.loc[m0.index, c]).abs().max()) for c in ["balacc", "spoof_recall"])
d4 = float((m0.bsr - cct.loc[m0.index, "trigger_bsr"]).abs().max())
print(f">> reproduction (rate 0, 12 runs): max|a_trans - p3_defense_clean_control trimmed_agg| = {d3:.2e}; BSR {d4:.2e}")
assert d3 < 1e-12 and d4 < 1e-12, "a_trans does not reproduce p3_defense_clean_control.csv"
print(">> direct prediction check vs defenses.trimmed_agg:", int(RUNS.get("checked_vs_defenses_py", pd.Series()).fillna(False).sum()), "runs identical")

# ---------------- recovery Eq.(3) ----------------
none = pd.read_csv(os.path.join(RES, "p3_defense.csv"))
none = none[none.defense == "none"].set_index(["attack", "rate", "fold", "seed"])
cb = pd.read_csv(os.path.join(RES, "p3_clean_baseline.csv"))
cb = cb[cb.model == "rf"].set_index(["fold", "seed"])
own0 = R[R.rate == 0].set_index(["variant", "fold", "seed"])
P_ = R[R.rate > 0].copy()
for met in ["balacc", "spoof_recall"]:
    bn = np.array([none.loc[(a, r, f, s), met] for a, r, f, s in zip(P_.attack, P_.rate, P_.fold, P_.seed)])
    bc_u = np.array([cb.loc[(f, s), met] for f, s in zip(P_.fold, P_.seed)])
    bc_o = np.array([own0.loc[(v, f, s), met] for v, f, s in zip(P_.variant, P_.fold, P_.seed)])
    for tag, bc in [("undef", bc_u), ("own", bc_o)]:
        den = bc - bn
        r = np.where(np.abs(den) > 1e-12, (P_[met].values - bn) / np.where(den == 0, np.nan, den), np.nan)
        P_[f"rec_{met}_{tag}_raw"] = r
        P_[f"rec_{met}_{tag}_clip"] = np.clip(r, 0, 1)
    P_[f"none_{met}"] = bn
P_["none_bsr"] = [none.loc[(a, r, f, s), "asr"] for a, r, f, s in zip(P_.attack, P_.rate, P_.fold, P_.seed)]
R0 = R[R.rate == 0].copy()
ALL = pd.concat([R0, P_], ignore_index=True)
ALL.to_csv(os.path.join(OUT, "r18_runs.csv"), index=False)
RUNS.to_csv(os.path.join(OUT, "r18_run_diagnostics.csv"), index=False)

# sanity: a_trans recovery vs r15 published (undefended ref, per-run clip)
chk = P_[(P_.variant == "a_trans") & (P_.attack == "targeted_flip")].groupby("rate")["rec_balacc_undef_clip"].mean()
print(">> a_trans targeted_flip BA recovery (undef ref, per-run clip):", chk.round(3).to_dict(),
      "(published trimmed 0.648-0.932)")

MET = ["balacc", "spoof_recall", "bsr", "rec_balacc_undef_clip", "rec_balacc_undef_raw",
       "rec_spoof_recall_undef_clip", "rec_spoof_recall_undef_raw",
       "rec_balacc_own_clip", "rec_balacc_own_raw", "rec_spoof_recall_own_clip", "rec_spoof_recall_own_raw"]
PA = ALL.groupby(["attack", "rate", "variant", "airframe"])[[m for m in MET if m in ALL]].mean().reset_index()
PA.to_csv(os.path.join(OUT, "r18_per_airframe.csv"), index=False)
g = PA.groupby(["attack", "rate", "variant"])
SUM = g.mean(numeric_only=True)
LO = g.min(numeric_only=True).add_suffix("_afmin"); HI = g.max(numeric_only=True).add_suffix("_afmax")
SUM = pd.concat([SUM, LO, HI], axis=1).reset_index()
# run-level mean of clipped recovery (= Eq.3 convention: clip per run, then average) equals airframe mean of seed means
SUM.to_csv(os.path.join(OUT, "r18_summary.csv"), index=False)

# consistency counts: variant vs a_trans per airframe (seed-averaged)
cons = []
for (atk, rate), sub in PA.groupby(["attack", "rate"]):
    piv = {m: sub.pivot(index="airframe", columns="variant", values=m) for m in ["balacc", "spoof_recall", "bsr"]}
    for v in VARIANTS:
        if v == "a_trans":
            continue
        rowc = {"attack": atk, "rate": rate, "variant": v}
        for m in ["balacc", "spoof_recall", "bsr"]:
            dlt = piv[m][v] - piv[m]["a_trans"]
            rowc[f"d_{m}_mean"] = float(dlt.mean())
            rowc[f"{m}_n_higher"] = int((dlt > 1e-12).sum()); rowc[f"{m}_n_lower"] = int((dlt < -1e-12).sum())
        cons.append(rowc)
CONS = pd.DataFrame(cons)
CONS.to_csv(os.path.join(OUT, "r18_consistency_vs_published.csv"), index=False)
# matched-model pairs: (variant, reference) differing in ONE factor only
PAIRS = [("b_ind", "b_trans_on_ind", "drop rule (val vs batch), inductive models, published ties"),
         ("b_ind_neutral", "b_trans_on_ind_neutral", "drop rule (val vs batch), inductive models, neutral ties"),
         ("b_ind", "b_ind_untrim5", "inductive 4 (val drop) vs untrimmed 5"),
         ("b_ind_neutral", "b_ind_untrim5", "inductive 4 neutral vs untrimmed 5"),
         ("b_ind_untrim5", "c_untrim5", "data loss of the validation split (untrimmed 5 vs 5)"),
         ("d_trans_neutral", "a_trans", "tie rule, transductive 4"),
         ("c_untrim5", "a_trans", "untrimmed 5 vs published")]
pr = []
for (atk, rate), sub in PA.groupby(["attack", "rate"]):
    for v, ref_, what in PAIRS:
        rowc = {"attack": atk, "rate": rate, "variant": v, "reference": ref_, "factor": what}
        for m in ["balacc", "spoof_recall", "bsr"]:
            p = sub.pivot(index="airframe", columns="variant", values=m)
            dlt = p[v] - p[ref_]
            rowc[f"d_{m}"] = float(dlt.mean())
            rowc[f"{m}_hi_lo"] = f"{int((dlt > 1e-12).sum())}/{int((dlt < -1e-12).sum())}"
        pr.append(rowc)
PR = pd.DataFrame(pr)
PR.to_csv(os.path.join(OUT, "r18_matched_pairs.csv"), index=False)

# ties in the published variant
TIE = RUNS.groupby(["attack", "rate"])[[c for c in RUNS.columns if "_tie_" in c or c.endswith("_n")
                                        or "changed" in c]].sum().reset_index()
for b in ["test", "trig"]:
    TIE[f"a_{b}_tie_share"] = TIE[f"a_{b}_tie_n"] / TIE[f"a_{b}_n"]
    TIE[f"a_{b}_tie_to_normal_share"] = TIE[f"a_{b}_tie_to_normal"] / TIE[f"a_{b}_tie_n"].replace(0, np.nan)
    TIE[f"c_{b}_tie_share"] = TIE[f"c_{b}_tie_n"] / TIE[f"c_{b}_n"]
    TIE[f"b_{b}_tie_share"] = TIE[f"b_{b}_tie_n"] / TIE[f"b_{b}_n"]
TIE.to_csv(os.path.join(OUT, "r18_ties.csv"), index=False)

# drop choice diagnostics
RUNS["most_poisoned_shard"] = [int(np.argmax(json.loads(p))) if sum(json.loads(p)) > 0 else -1 for p in RUNS.poison_per_shard]
RUNS["trans_test_vs_trig_same"] = RUNS.trans_drop_test == RUNS.trans_drop_trig
RUNS["ind_vs_trans_test_same"] = RUNS.ind_drop == RUNS.trans_drop_test
DROP = RUNS.groupby(["attack", "rate"]).agg(
    n=("seed", "size"), trans_test_eq_trig=("trans_test_vs_trig_same", "sum"),
    ind_eq_trans_test=("ind_vs_trans_test_same", "sum"),
    n_fit=("n_fit", "mean"), n_val=("n_val", "mean"), n_purge=("n_purge", "mean"),
    val_poison=("val_poison", "mean"), n_poison=("n_poison", "mean")).reset_index()
DROP.to_csv(os.path.join(OUT, "r18_drop_choice.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("\n== summary (mean over 4 airframes [airframe min, max]) ==")
for _, r in SUM.iterrows():
    def f(m):
        return f"{r[m]:.3f}[{r[m + '_afmin']:.3f},{r[m + '_afmax']:.3f}]" if m in r and pd.notna(r[m]) else "  -  "
    print(f" {r.attack:13s} {r.rate:.1f} {r.variant:18s} BA {f('balacc')} Rec {f('spoof_recall')} BSR {f('bsr')} "
          f"recBA {f('rec_balacc_undef_clip')} raw {f('rec_balacc_undef_raw')} recRec {f('rec_spoof_recall_undef_clip')} raw {f('rec_spoof_recall_undef_raw')}")
print("\n== consistency vs a_trans (airframes higher/lower of 4) ==")
print(CONS.round(4).to_string(index=False))
print("\n== matched pairs (airframes higher/lower of 4) ==")
print(PR.round(4).to_string(index=False))
print("\n== ties (published 4-vote) ==")
print(TIE[["attack", "rate", "a_test_tie_n", "a_test_n", "a_test_tie_share", "a_test_tie_to_normal",
           "a_test_tie_involves_normal", "a_trig_tie_n", "a_trig_n", "a_trig_tie_to_normal",
           "d_test_changed_vs_a", "d_trig_changed_vs_a", "c_test_tie_n", "c_trig_tie_n", "b_test_tie_n"]].to_string(index=False))
print("\n== drop choice ==")
print(DROP.round(1).to_string(index=False))
print(f"\n>> written r18_*.csv to {OUT}  ({time.time() - t0:.0f}s)")
