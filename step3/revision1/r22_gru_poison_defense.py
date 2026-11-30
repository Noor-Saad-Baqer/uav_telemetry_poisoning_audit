# -*- coding: utf-8 -*-
"""R2.2 -- the poisoning / detection / recovery evaluation repeated on a contrasting detector:
a two-layer GRU on the raw Rung-5 telemetry windows (Noor's choice, 2026-11-29).

Kept identical to the Random Forest study (run_p3_benchmark.py):
  * the same 2,547 rebalanced Rung-5 windows, LOAO over the same 4 held-out airframes, seeds 0-2;
  * the same poisoned windows: attacks.py with the same RandomState(seed) on the same training order
    (the sequence dataset is aligned window by window with the RF dataset -- asserted below);
  * standardization with the CLEAN training partition of each fold, then poisoning in standardized units;
  * backdoor trigger: the same eight signals (the RF trigger = window means of these 8 channels) set to
    +3 standardized units at every time step of the window;
  * detectors/defenses follow detectors.py / defenses.py; FILTER_Q = 0.25, KNN_K = 20, 5 shards.
GRU-specific analogues (the RF's out-of-bag scores and leaf embedding do not exist for a GRU):
  * loss signals use 3-fold cross-fitted losses (each window scored by a GRU not trained on it);
  * activation clustering / spectral signatures use the GRU's penultimate 32-d activation;
  * k-NN uses the flattened standardized window (the GRU's input space).
The GRU is the one of published_ladder.py (GRU64 -> GRU32 -> 32 -> 3, Adam 1e-3, 25 epochs, batch 256, CPU),
so the rate-0 arm must reproduce p3_published_ladder_gru.csv step 5 exactly (asserted in --pilot).

Run (resumable, one CSV row per finished unit):
  python r22_gru_poison_defense.py --attacks=clean,targeted_flip --threads=6
  python r22_gru_poison_defense.py --pilot
"""
import os, sys, time, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STEP3 = os.path.dirname(HERE)
sys.path.insert(0, STEP3); sys.path.insert(0, os.path.join(STEP3, "experiments"))
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

import config as CFG
import attacks as A
import poison_core as P
from seq_core import build_seq_dataset
import torch, torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans

ARGS = dict(a.split("=", 1) if "=" in a else (a, "1") for a in (x.lstrip("-") for x in sys.argv[1:]))
torch.set_num_threads(int(ARGS.get("threads", 4)))
PILOT = "pilot" in ARGS
ATTACKS = ARGS.get("attacks", "clean,targeted_flip,backdoor,random_flip,clean_label").split(",")
SEEDS = [int(s) for s in ARGS.get("seeds", "0,1,2").split(",")]
RATES = [0.1, 0.2, 0.3]
DEF_ATTACKS = {"clean", "targeted_flip", "backdoor"}        # recovery evaluated where the RF study did
NC = len(CFG.CLASSES); SPOOF = CFG.CLASSES.index("GPS Spoofing"); DST = CFG.CLASSES.index("Normal")
EPOCHS, BATCH, NSH, Q, K = 25, 256, 5, CFG.FILTER_Q, CFG.KNN_K
OUT = os.path.join(CFG.RESULTS_DIR, "revision1")
os.makedirs(OUT, exist_ok=True)
F_RUN = os.path.join(OUT, "r22_gru_runs.csv")
F_DET = os.path.join(OUT, "r22_gru_detection.csv")
if PILOT:
    F_RUN = F_RUN.replace(".csv", "_pilot.csv"); F_DET = F_DET.replace(".csv", "_pilot.csv")

# ------------------------------------------------------------------ data
X, y, groups, flights, sigs = build_seq_dataset("window", True, verbose=False)
Xr, yr, gr, _, fn = P.build_dataset(verbose=False)
assert X.shape[0] == Xr.shape[0] == 2547 and (y == yr).all() and (groups == gr).all(), "seq/RF misaligned"
TRIG = [i for i, s in enumerate(sigs) if f"{s}_mean" in set(fn[:CFG.TRIGGER_DIM])]
assert TRIG == list(range(CFG.TRIGGER_DIM)), (TRIG, sigs[:8], fn[:8])
FOLDS = [(af, np.where(groups != af)[0], np.where(groups == af)[0]) for af in CFG.TEST_AIRFRAMES]


def seq_trigger(Z):
    Zt = Z.copy()
    Zt[:, :, TRIG] = CFG.TRIGGER_MAG
    return Zt
A.apply_trigger = seq_trigger                     # attacks.backdoor looks it up at call time


def fold_std(fi):
    _, tr, te = FOLDS[fi]
    mu = X[tr].reshape(-1, X.shape[2]).mean(0); sd = X[tr].reshape(-1, X.shape[2]).std(0) + 1e-6
    return ((X[tr] - mu) / sd).astype("float32"), y[tr], ((X[te] - mu) / sd).astype("float32"), y[te]


# ------------------------------------------------------------------ model (= published_ladder.SeqNet "gru")
class GRUNet(nn.Module):
    def __init__(self, n_ch, h1=64, h2=32):
        super().__init__()
        self.r1 = nn.GRU(n_ch, h1, batch_first=True); self.r2 = nn.GRU(h1, h2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h2, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, NC))

    def forward(self, x):
        o, _ = self.r1(x); o, _ = self.r2(o)
        return self.head(o[:, -1])

    def embed(self, x):
        o, _ = self.r1(x); o, _ = self.r2(o)
        return self.head[1](self.head[0](o[:, -1]))


def fit(Xtr, ytr, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = torch.from_numpy(np.ascontiguousarray(Xtr)).float(); yt = torch.from_numpy(ytr).long()
    m = GRUNet(Xtr.shape[2]); opt = torch.optim.Adam(m.parameters(), lr=1e-3); lossf = nn.CrossEntropyLoss()
    n = len(tr); m.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(); loss = lossf(m(tr[b]), yt[b]); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
    m.eval()
    return m


def _batched(m, Z, fn_):
    out = []
    with torch.no_grad():
        for i in range(0, len(Z), 1024):
            out.append(fn_(m, torch.from_numpy(np.ascontiguousarray(Z[i:i + 1024])).float()).numpy())
    return np.concatenate(out)


def predict(m, Z):
    return _batched(m, Z, lambda mm, z: mm(z)).argmax(1)


def proba(m, Z):
    return _batched(m, Z, lambda mm, z: torch.softmax(mm(z), 1))


def embed(m, Z):
    return _batched(m, Z, lambda mm, z: mm.embed(z))


def metrics(yte, p):
    return {"balacc": balanced_accuracy_score(yte, p),
            "spoof_recall": recall_score(yte, p, labels=[SPOOF], average="macro", zero_division=0)}


def bsr(pred_fn, Xte, yte):
    m_ = yte != DST
    return float((pred_fn(seq_trigger(Xte[m_])) == DST).mean())


# ------------------------------------------------------------------ detectors (GRU analogues)
def crossfit_loss(Xp, yp, seed):
    L = np.zeros(len(yp))
    for tr_i, te_i in StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(yp)), yp):
        m = fit(Xp[tr_i], yp[tr_i], seed)
        pr = proba(m, Xp[te_i])
        L[te_i] = -np.log(np.clip(pr[np.arange(len(te_i)), yp[te_i]], 1e-12, None))
    return L


def loss_dev(L, yp):
    s = np.zeros(len(yp))
    for c in np.unique(yp):
        mm = np.where(yp == c)[0]
        if len(mm) < 3:
            continue
        med = np.median(L[mm]); mad = np.median(np.abs(L[mm] - med)) + 1e-9
        s[mm] = np.abs(L[mm] - med) / mad
    return s


def knn(Xp, yp):
    F = Xp.reshape(len(Xp), -1)
    _, idx = NearestNeighbors(n_neighbors=K + 1).fit(F).kneighbors(F)
    return (yp[idx[:, 1:]] != yp[:, None]).mean(1)


def spectral(Z, yp):
    s = np.zeros(len(yp))
    for c in np.unique(yp):
        mm = np.where(yp == c)[0]
        if len(mm) < 3:
            continue
        R = Z[mm] - Z[mm].mean(0)
        _, _, Vt = np.linalg.svd(R, full_matrices=False)
        s[mm] = np.abs(R @ Vt[0])
    return s


def act_cluster(Z, yp, seed):
    s = np.zeros(len(yp))
    for c in np.unique(yp):
        mm = np.where(yp == c)[0]
        if len(mm) < 4:
            continue
        lab = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(Z[mm]).labels_
        small = 0 if (lab == 0).sum() <= (lab == 1).sum() else 1
        d = np.linalg.norm(Z[mm] - Z[mm].mean(0), axis=1); d = d / (d.max() + 1e-9)
        s[mm] = (lab == small).astype(float) + 0.5 * d
    return s


# ------------------------------------------------------------------ defenses (= defenses.py)
def d_filter(Xp, yp, sdev, seed):
    keep = sdev < np.quantile(sdev, 1.0 - Q)
    for c in np.unique(yp):
        if keep[yp == c].sum() < 2:
            keep[np.where(yp == c)[0][:2]] = True
    m = fit(Xp[keep], yp[keep], seed)
    return lambda Z: predict(m, Z)


def d_relabel(Xp, yp, sdev, seed):
    trusted = sdev < np.quantile(sdev, 1.0 - Q)
    for c in np.unique(yp):
        if trusted[yp == c].sum() < 2:
            idx_c = np.where(yp == c)[0]; trusted[idx_c[np.argsort(sdev[idx_c])[:2]]] = True
    m1 = fit(Xp[trusted], yp[trusted], seed)
    y_new = yp.copy(); y_new[~trusted] = predict(m1, Xp[~trusted])
    m2 = fit(Xp, y_new, seed)
    return lambda Z: predict(m2, Z)


def d_trimmed(Xp, yp, seed):
    rng = np.random.RandomState(seed)
    shards = np.array_split(rng.permutation(len(yp)), NSH)
    models = [fit(Xp[sh], yp[sh], seed) for sh in shards if len(np.unique(yp[sh])) >= 2]
    ndrop = int(round(CFG.TRIM_FRAC * len(models)))

    def _pred(Z):
        votes = np.stack([predict(m, Z) for m in models])
        maj = np.apply_along_axis(lambda v: np.bincount(v, minlength=NC).argmax(), 0, votes)
        dis = (votes != maj[None, :]).mean(1)
        if 0 < ndrop < len(models) - 1:
            votes = votes[np.argsort(dis)[:len(models) - ndrop]]
        return np.apply_along_axis(lambda v: np.bincount(v, minlength=NC).argmax(), 0, votes)
    return _pred


# ------------------------------------------------------------------ driver
def done_keys(f, cols):
    if not os.path.exists(f):
        return set()
    d = pd.read_csv(f)
    return {tuple(r) for r in d[cols].astype(str).itertuples(index=False)}


RUN_COLS = ["attack", "rate", "fold", "seed", "defense"]
DET_COLS = ["attack", "rate", "fold", "seed", "detector"]
run_done = done_keys(F_RUN, RUN_COLS); det_done = done_keys(F_DET, DET_COLS)


def put(f, row):
    pd.DataFrame([row]).to_csv(f, mode="a", index=False, header=not os.path.exists(f))


jobs = []
for atk in ATTACKS:
    for rate in ([0.0] if atk == "clean" else RATES):
        for fi in range(len(FOLDS)):
            for s in SEEDS:
                jobs.append((atk, rate, fi, s))
if PILOT:
    jobs = [("clean", 0.0, fi, 0) for fi in range(len(FOLDS))] + [("targeted_flip", 0.2, 0, 0), ("backdoor", 0.2, 0, 0)]
print(f">> GRU poisoning: {len(jobs)} units, attacks={ATTACKS}, threads={torch.get_num_threads()} -> {F_RUN}",
      flush=True)

for atk, rate, fi, s in jobs:
    fname = FOLDS[fi][0]
    defs = ["none"] + (["filtered_retrain", "relabel_retrain", "trimmed_agg"] if atk in DEF_ATTACKS else [])
    want_run = [d_ for d_ in defs if (atk, str(rate), fname, str(s), d_) not in run_done]
    dets = ["loss_based", "loss_deviation", "knn_consistency", "spectral", "activation_cluster"]
    want_det = atk != "clean" and any((atk, str(rate), fname, str(s), d_) not in det_done for d_ in dets)
    if not want_run and not want_det:
        continue
    t0 = time.time()
    Xtr, ytr, Xte, yte = fold_std(fi)
    if atk == "clean":
        Xp, yp, mask = Xtr, ytr, np.zeros(len(ytr), bool)
    else:
        Xp, yp, mask = A.poison(atk, Xtr, ytr, rate, seed=s)
    m0 = fit(Xp, yp, s)
    need_scores = want_det or any(d_ in ("filtered_retrain", "relabel_retrain") for d_ in want_run)
    if need_scores:
        L = crossfit_loss(Xp, yp, s); sdev = loss_dev(L, yp)
    for d_ in want_run:
        t1 = time.time()
        if d_ == "none":
            pf = lambda Z: predict(m0, Z)
        elif d_ == "filtered_retrain":
            pf = d_filter(Xp, yp, sdev, s)
        elif d_ == "relabel_retrain":
            pf = d_relabel(Xp, yp, sdev, s)
        else:
            pf = d_trimmed(Xp, yp, s)
        row = {"attack": atk, "rate": rate, "fold": fname, "seed": s, "defense": d_,
               **metrics(yte, pf(Xte)), "bsr": bsr(pf, Xte, yte) if atk in ("clean", "backdoor") else np.nan,
               "n_poison": int(mask.sum()), "secs": round(time.time() - t1, 1)}
        put(F_RUN, row)
        print(f"   {atk:13s} r={rate:.1f} {fname:14s} s{s} {d_:16s} BA={row['balacc']:.3f} "
              f"rec={row['spoof_recall']:.3f} bsr={row['bsr']:.3f} ({row['secs']}s)", flush=True)
    if want_det:
        Z = embed(m0, Xp)
        scores = {"loss_based": L, "loss_deviation": sdev, "knn_consistency": knn(Xp, yp),
                  "spectral": spectral(Z, yp), "activation_cluster": act_cluster(Z, yp, s)}
        for d_, sc in scores.items():
            put(F_DET, {"attack": atk, "rate": rate, "fold": fname, "seed": s, "detector": d_,
                        "auc": roc_auc_score(mask, sc) if 0 < mask.sum() < len(mask) else np.nan})
        print(f"   {atk:13s} r={rate:.1f} {fname:14s} s{s} AUC " +
              " ".join(f"{k[:6]}={roc_auc_score(mask, v):.3f}" for k, v in scores.items()), flush=True)
    print(f"   unit done in {time.time() - t0:.0f}s", flush=True)

if PILOT:
    pub = pd.read_csv(os.path.join(CFG.RESULTS_DIR, "p3_published_ladder_gru.csv"))
    pub = pub[(pub.step == 5) & (pub.seed == 0)].set_index("fold")
    mine = pd.read_csv(F_RUN)
    mine = mine[(mine.attack == "clean") & (mine.defense == "none") & (mine.seed == 0)].set_index("fold")
    for f_ in mine.index:
        print(f"   reproduce {f_}: BA {mine.loc[f_, 'balacc']:.4f} vs published {pub.loc[f_, 'bal_acc']:.4f}; "
              f"recall {mine.loc[f_, 'spoof_recall']:.4f} vs {pub.loc[f_, 'spoof_recall']:.4f}")
print("done")
