# -*- coding: utf-8 -*-
# =====================================================================
#  R1.3 — split the Rung 3 -> Rung 4 step into its three changes
# ---------------------------------------------------------------------
#  Rung 3 -> Rung 4 (protocol_ladder.py) changes three things at once
#  (poison_core.build_dataset):
#     (L) labels: whole flight -> window (attack only if active frac >= 0.5)
#     (T) transition windows (attack flights, 0 < frac < 0.5) dropped
#     (B) class balancing (NORMAL_RATIO = 3, window mode only)
#  ladder_confound_check.py's arm 3a = L + T together (window mode always
#  drops transition windows), so its "labels alone" share includes T.
#
#  Arms (85 features, LOAO, RF 200 trees, seeds 0-2, StandardScaler: as
#  protocol_ladder.py / ladder_confound_check.py):
#     R3        flight labels, all windows                    (= published Rung 3)
#     L_maj     window labels, transition windows KEPT, labelled by the 50% rule
#               (frac < 0.5 -> Normal), no balancing           (L only)
#     L_atk     as L_maj but kept transition windows labelled as the flight's
#               attack class (sensitivity: the other possible label)
#     R3a       window labels, transition windows dropped, no balancing (L+T)
#     LB_maj    L_maj + balancing (other order: L, B, then T)
#     R4        window labels, dropped, balanced              (= published Rung 4)
#  Sanity (hard stop): the arrays for R3 / R3a / R4 must equal those of
#  poison_core.build_dataset for the same settings, and R3 / R3a / R4 must
#  reproduce p3_protocol_ladder.csv / p3_ladder_confound.csv to 3 decimals.
#  Resumable: one row per (arm, fold, seed) appended to the CSV.
#
#  Out: results/cases/poison_w50/revision1/r13_rung34_decomposition_runs.csv
#       results/cases/poison_w50/revision1/r13_rung34_decomposition.csv
# =====================================================================
import os, sys, gc, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
HERE = os.path.dirname(os.path.abspath(__file__))
STEP3 = os.path.dirname(HERE)
sys.path.insert(0, STEP3); sys.path.insert(0, os.path.join(STEP3, "experiments"))
import config as CFG
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, accuracy_score, recall_score

SEEDS = [0, 1, 2]
NC = len(CFG.CLASSES)
SPOOF = CFG.CLASSES.index("GPS Spoofing")
OUTD = os.path.join(CFG.RESULTS_DIR, "revision1")
os.makedirs(OUTD, exist_ok=True)
RUNS = os.path.join(OUTD, "r13_rung34_decomposition_runs.csv")
AGG = os.path.join(OUTD, "r13_rung34_decomposition.csv")


def load_core(label_mode, normal_ratio):
    CFG.LABEL_MODE = label_mode
    CFG.EXCLUDE_LABEL_FEATURES = False
    CFG.NORMAL_RATIO = normal_ratio
    if "poison_core" in sys.modules:
        del sys.modules["poison_core"]
    import poison_core as P
    return P


# ---- one pass over the flights: every window with its active fraction ----
P = load_core("window", None)
tx_base = P._tx_baselines()
Xs, cls_ids, fracs, gs, fs = [], [], [], [], []
for af, cls, paths in P.discover_flights():
    df, sigs = P._fuse(paths)
    active = P._active_mask(df, cls, af, tx_base)
    A = df[sigs].apply(pd.to_numeric, errors="coerce")
    A = A.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0).values.astype("float64")
    n = len(A)
    if n < CFG.WINDOW:
        continue
    cid = CFG.CLASSES.index(cls)
    for st in range(0, n - CFG.WINDOW + 1, CFG.STRIDE):
        Xs.append(P._window_feats(A[st:st + CFG.WINDOW]))
        cls_ids.append(cid); fracs.append(active[st:st + CFG.WINDOW].mean())
        gs.append(af); fs.append(f"{af}|{cls}")
    del df, A
XALL = np.asarray(Xs, dtype="float32"); del Xs
XALL = np.clip(np.nan_to_num(XALL, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
CID = np.asarray(cls_ids, dtype="int64"); FRAC = np.asarray(fracs)
G = np.asarray(gs); F = np.asarray(fs)
TRANS = (FRAC > 0) & (FRAC < CFG.ACTIVE_FRAC) & (CID != 0)
YWIN = np.where(FRAC >= CFG.ACTIVE_FRAC, CID, 0)
print(f">> all windows={len(CID)}  transition windows={int(TRANS.sum())} "
      f"(spoof flights {int((TRANS & (CID == SPOOF)).sum())}, DoS flights "
      f"{int((TRANS & (CID == 2)).sum())})", flush=True)


def balance(idx, y):
    """poison_core.build_dataset balancing, replayed on the subset idx (same order, same RNG)."""
    yy = y[idx]; ff = F[idx]
    counts = np.bincount(yy, minlength=NC)
    atk = [c for c in counts[1:] if c > 0]
    cap = int(3.0 * min(atk))
    rng = np.random.RandomState(0)
    keep = []
    for c in range(NC):
        idx_c = np.where(yy == c)[0]
        if len(idx_c) <= cap:
            keep += list(idx_c); continue
        per_flight = {}
        for i in idx_c:
            per_flight.setdefault(ff[i], []).append(i)
        share = max(1, cap // len(per_flight))
        sub = []
        for fl, ii in per_flight.items():
            sub += list(rng.permutation(np.array(ii))[:share])
        keep += sub
    return idx[np.sort(np.array(keep))]


ALL = np.arange(len(CID))
Y_LATK = np.where(TRANS, CID, YWIN)
ARMS = {}
ARMS["R3"] = (ALL, CID)
ARMS["L_maj"] = (ALL, YWIN)
ARMS["L_atk"] = (ALL, Y_LATK)
ARMS["R3a"] = (ALL[~TRANS], YWIN)
ARMS["LB_maj"] = (balance(ALL, YWIN), YWIN)
ARMS["R4"] = (balance(ALL[~TRANS], YWIN), YWIN)

# ---- sanity 1: arrays equal poison_core.build_dataset for R3 / R3a / R4 ----
for arm, lm, nr in (("R3", "flight", 3.0), ("R3a", "window", None), ("R4", "window", 3.0)):
    Pc = load_core(lm, nr)
    X0, y0, g0, f0, _ = Pc.build_dataset(verbose=False)
    idx, yl = ARMS[arm]
    ok = (len(idx) == len(y0) and np.array_equal(yl[idx], y0) and np.array_equal(G[idx], g0)
          and np.array_equal(XALL[idx], X0))
    print(f">> sanity arrays {arm}: n={len(idx)} vs build_dataset n={len(y0)} -> {'OK' if ok else 'MISMATCH'}",
          flush=True)
    if not ok:
        sys.exit(f"!! {arm} does not reproduce build_dataset — stop")
    del X0
P = load_core("window", 3.0)

done = set()
if os.path.exists(RUNS):
    prev = pd.read_csv(RUNS)
    done = {(r.arm, r.fold, int(r.seed)) for r in prev.itertuples()}

for arm, (idx, yl) in ARMS.items():
    X = XALL[idx]; y = yl[idx]; g = G[idx]
    for af, tr, te in P.loao_folds(g):
        for s in SEEDS:
            if (arm, af, s) in done:
                continue
            sc = StandardScaler().fit(X[tr])
            m = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=s)
            m.fit(sc.transform(X[tr]), y[tr])
            p = m.predict(sc.transform(X[te]))
            del m; gc.collect()
            row = {"arm": arm, "fold": af, "seed": s, "n": len(y), "n_train": len(tr), "n_test": len(te),
                   "spoof_frac": float((y == SPOOF).mean()),
                   "raw_acc": accuracy_score(y[te], p),
                   "bal_acc": balanced_accuracy_score(y[te], p),
                   "spoof_recall": recall_score(y[te], p, labels=[SPOOF], average="macro", zero_division=0)}
            pd.DataFrame([row]).to_csv(RUNS, mode="a", header=not os.path.exists(RUNS), index=False)
            print(f"   {arm:7s} {af:16s} s{s}  BA={row['bal_acc']:.3f}  spoofRec={row['spoof_recall']:.3f}",
                  flush=True)

# ---- aggregate: seeds within fold, then folds (unit = airframe) ----
d = pd.read_csv(RUNS)
pf = d.groupby(["arm", "fold"])[["bal_acc", "spoof_recall"]].mean().reset_index()
agg = pf.groupby("arm").agg(bal_acc=("bal_acc", "mean"), bal_min=("bal_acc", "min"), bal_max=("bal_acc", "max"),
                            spoof_recall=("spoof_recall", "mean"), rec_min=("spoof_recall", "min"),
                            rec_max=("spoof_recall", "max"))
agg["n"] = d.groupby("arm")["n"].first()
agg = agg.loc[[a for a in ARMS if a in agg.index]]
agg.to_csv(AGG)
pf.to_csv(os.path.join(OUTD, "r13_rung34_decomposition_per_airframe.csv"), index=False)
print(agg.round(3).to_string())

# ---- sanity 2: published numbers ----
pub = {"R3": (0.614, 0.177), "R3a": (0.889, 0.874), "R4": (0.920, 0.957)}
for a, (b, r) in pub.items():
    if a in agg.index:
        ok = round(agg.loc[a, "bal_acc"], 3) == b and round(agg.loc[a, "spoof_recall"], 3) == r
        print(f">> sanity published {a}: BA {agg.loc[a, 'bal_acc']:.3f} (pub {b}) "
              f"rec {agg.loc[a, 'spoof_recall']:.3f} (pub {r}) -> {'OK' if ok else 'MISMATCH'}")

if all(a in agg.index for a in ARMS):
    v = agg[["bal_acc", "spoof_recall"]]
    print("\nOrder 1: R3 -> L_maj (labels) -> R3a (+transition exclusion) -> R4 (+balancing)")
    for a, b in (("R3", "L_maj"), ("L_maj", "R3a"), ("R3a", "R4"), ("R3", "R4")):
        print(f"   {a:6s} -> {b:6s}  dBA={v.loc[b, 'bal_acc'] - v.loc[a, 'bal_acc']:+.3f}  "
              f"dRec={v.loc[b, 'spoof_recall'] - v.loc[a, 'spoof_recall']:+.3f}")
    print("Order 2: R3 -> L_maj (labels) -> LB_maj (+balancing) -> R4 (+transition exclusion)")
    for a, b in (("L_maj", "LB_maj"), ("LB_maj", "R4")):
        print(f"   {a:6s} -> {b:6s}  dBA={v.loc[b, 'bal_acc'] - v.loc[a, 'bal_acc']:+.3f}  "
              f"dRec={v.loc[b, 'spoof_recall'] - v.loc[a, 'spoof_recall']:+.3f}")
