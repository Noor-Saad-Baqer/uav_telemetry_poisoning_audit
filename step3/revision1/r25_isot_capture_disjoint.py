# -*- coding: utf-8 -*-
"""R2.5 -- ISOT network track re-evaluated on CAPTURE-DISJOINT folds with the FIXED MAD-floor filter.

Reviewer R2.5: random row splits can keep rows of the same capture on both sides; the zero-MAD
adjustment was added after seeing the failure.  Here:

  (A) Reproduction gate.  The published random-split pipeline (framework/stage3_poisoning/
      network_poison.py: load_track('isot','dev') -> split(seed) -> RFVictim) is re-run for seed 0
      (clean and targeted flip 40 %) and asserted equal to framework/results/stage3/s3_network_poison.csv.

  (B) Capture-disjoint evaluation.  Unit = one pcap-derived CSV (one capture).  Only the dev rows of
      each capture (first 80 %, manifest cut) are read -- the sealed tails stay sealed.  Files are
      assigned to K folds round-robin WITHIN each raw attack folder (after a seeded shuffle), so every
      unified class has >= 1 capture in train and >= 1 in test in every fold (asserted).  A capture is
      never on both sides.  Feature spec = the cached dev spec used for the paper (51 features).
      Train rows capped at 4,200 per unified class (= 70 % of the paper's 6,000 cap); test = all
      sampled rows of the held-out captures (<= 3,000 dev rows per capture).  Scaler fit on train only.

      Defence = poison_lib.defend('filtered_retrain_v2' / 'relabel_retrain_v2'): MAD floor 1e-3 and
      inclusive threshold exactly as published.  NO parameter is tuned here.

Outputs (step3/results/cases/poison_w50/revision1/):
  r25_isot_reproduction.csv     published vs reproduced (seed 0)
  r25_isot_captures.csv         one row per capture: class, rows, dev rows, sampled rows, ts span, date, folds
  r25_isot_fold_composition.csv per rep/fold: train/test captures and rows per raw folder
  r25_isot_folds.csv            per rep/fold/attack/rate/defence: balacc, target recall, BSR, filter stats
  r25_isot_per_capture.csv      per held-out capture and run: own-class recall, BSR
  r25_isot_summary.csv          across folds: mean/min/max + paired v2-vs-none counts
  r25_isot_target_captures.csv  per target-class capture: clean / tf20 / tf40 recall without and with v2
Run:  python r25_isot_capture_disjoint.py [--reps 2] [--folds 5] [--skip-repro]
"""
import os, sys, json, time, argparse, datetime
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))                    # UAV_Detection
FW = os.path.join(ROOT, "framework")
sys.path.insert(0, FW)
sys.path.insert(0, os.path.join(FW, "stage3_poisoning"))
from sklearn.preprocessing import StandardScaler                 # noqa: E402
from common import paths as P, data as D, taxonomy as T, sealing as S   # noqa: E402
import poison_lib as L                                           # noqa: E402
import network_poison as NP                                      # noqa: E402

OUT = os.path.join(ROOT, "step3", "results", "cases", "poison_w50", "revision1")
os.makedirs(OUT, exist_ok=True)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

assert not P.QUICK, "FW_QUICK must not be set"
PER_FILE = 3000            # max dev rows sampled per capture
TRAIN_CAP = 4200           # per unified class in train (0.7 x 6000)
SRC_NAME, DST_NAME = NP.SRC_NAME, NP.DST_NAME     # Spoofing/Identity -> Normal
RUNS = [("clean", 0.0, ["none"]),
        ("targeted_flip", 0.2, ["none", "filtered_retrain_v2", "relabel_retrain_v2"]),
        ("targeted_flip", 0.4, ["none", "filtered_retrain_v2", "relabel_retrain_v2"]),
        ("backdoor", 0.2, ["none", "filtered_retrain_v2"]),
        ("backdoor", 0.4, ["none"])]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ---------------------------------------------------------------- (A) reproduction gate
def reproduce():
    pub = pd.read_csv(os.path.join(P.RESULTS, "stage3", "s3_network_poison.csv"))
    pub = pub[(pub.track == "isot") & (pub.seed == 0) & (pub.defence == "none")]
    d = D.load_track("isot", "dev", unified=True)
    nc, cls = len(d["classes"]), d["classes"]
    src, dst = cls.index(SRC_NAME), cls.index(DST_NAME)
    Xtr, ytr, Xte, yte = NP.split(d, 0)
    rows = []
    for atk, rate in [("clean", 0.0), ("targeted_flip", 0.4)]:
        if atk == "clean":
            Xp, yp = Xtr, ytr
        else:
            Xp, yp, _ = L.poison(atk, Xtr, ytr, rate, 0, nc, src, dst)
        m = L.RFVictim(nc, 0).fit(Xp, yp)
        r = L.scores(yte, m.predict(Xte), src, nc)
        r["bsr"] = L.backdoor_success(m.predict, Xte, yte, dst)
        p = pub[(pub.attack == atk) & np.isclose(pub.rate, rate)].iloc[0]
        for k in ["balacc", "target_recall", "bsr"]:
            rows.append(dict(attack=atk, rate=rate, metric=k, published=float(p[k]), reproduced=float(r[k]),
                             n_train_published=int(p.n_train), n_train_reproduced=int(len(yp))))
    df = pd.DataFrame(rows)
    df["abs_diff"] = (df.published - df.reproduced).abs()
    df.to_csv(os.path.join(OUT, "r25_isot_reproduction.csv"), index=False)
    print(df.to_string())
    assert (df.abs_diff < 1e-9).all() and (df.n_train_published == df.n_train_reproduced).all(), \
        "reproduction of the published random-split number FAILED"
    log("reproduction gate passed (seed 0 clean + targeted_flip 40 % match the published CSV exactly)")
    del d


# ---------------------------------------------------------------- (B) capture-level loader
def load_spec():
    with open(os.path.join(P.CACHE, "feature_spec_isot.json"), encoding="utf-8") as f:
        return json.load(f)


def load_pool():
    cache = os.path.join(OUT, "r25_isot_dev_pool.npz")
    cap_csv = os.path.join(OUT, "r25_isot_captures.csv")
    if os.path.exists(cache) and os.path.exists(cap_csv):
        z = np.load(cache, allow_pickle=True)
        log(f"pool loaded from cache {z['X'].shape}")
        return z["X"], z["file_id"], list(z["feat"]), pd.read_csv(cap_csv)
    spec = load_spec()
    cuts = S.isot_cuts()
    Xs, fids, caps = [], [], []
    for i, (folder, f, rel) in enumerate(D.isot_files()):
        cut = int(cuts[rel]["cut"])                     # dev rows = positions [0, cut)
        rng = np.random.RandomState(42 + i)
        pick = np.sort(rng.choice(cut, min(cut, PER_FILE), replace=False))
        parts, off, tmin, tmax = [], 0, np.inf, -np.inf
        for ch in pd.read_csv(f, low_memory=False, chunksize=200_000, nrows=cut):
            n = len(ch)
            ts = pd.to_numeric(ch["ts"], errors="coerce")
            tmin, tmax = min(tmin, ts.min()), max(tmax, ts.max())
            sel = pick[(pick >= off) & (pick < off + n)] - off
            parts.append(ch.iloc[sel])
            off += n
        assert off == cut, (rel, off, cut)
        g = pd.concat(parts, ignore_index=True)
        feat_cols = [c for c in g.columns if c not in D.ISOT_DROP]
        X, ok, feat, _ = D._numeric_matrix(g, feat_cols, verbose=False, spec=spec)
        Xs.append(X); fids.append(np.full(len(X), i, np.int32))
        caps.append(dict(file_id=i, folder=folder, unified=str(T.to_category([folder])[0]), file=rel,
                         n_rows=int(cuts[rel]["n_rows"]), n_dev=cut, n_sampled=int(len(g)), n_used=int(ok.sum()),
                         ts_start=float(tmin), ts_end=float(tmax),
                         date_utc=datetime.datetime.utcfromtimestamp(tmin).strftime("%Y-%m-%d"),
                         minutes=float((tmax - tmin) / 60)))
        log(f"  {rel}: dev {cut:,} -> sampled {len(g):,} (ok {ok.sum():,})")
    X = np.concatenate(Xs).astype(np.float32)
    fid = np.concatenate(fids)
    capdf = pd.DataFrame(caps)
    assert feat == spec["keep"], "feature list differs from the published spec"
    np.savez_compressed(cache, X=X, file_id=fid, feat=np.array(feat, dtype=object))
    capdf.to_csv(cap_csv, index=False)
    return X, fid, feat, capdf


def assign_folds(capdf, K, rep):
    rng = np.random.RandomState(1000 + rep)
    fold = np.full(len(capdf), -1, int)
    for folder in sorted(capdf.folder.unique()):
        ids = capdf.index[capdf.folder == folder].to_numpy()
        ids = ids[rng.permutation(len(ids))]
        off = rng.randint(K)
        for j, i in enumerate(ids):
            fold[i] = (off + j) % K
    for k in range(K):                                   # every unified class on both sides
        for u in capdf.unified.unique():
            m = capdf.unified == u
            assert ((fold == k) & m).any() and ((fold != k) & m).any(), (rep, k, u)
    return fold


# ---------------------------------------------------------------- (B) one fold
def run_fold(X, fid, capdf, classes, fold, rep, k, rows_f, rows_c):
    nc = len(classes)
    src, dst = classes.index(SRC_NAME), classes.index(DST_NAME)
    cls_of_file = np.array([classes.index(u) for u in capdf.unified])
    y_all = cls_of_file[fid]
    test_files = np.where(fold == k)[0]
    is_test = np.isin(fid, test_files)
    rng = np.random.RandomState(500 + 100 * rep + k)
    tr = []
    for c in range(nc):
        idx = np.where(~is_test & (y_all == c))[0]
        if len(idx) > TRAIN_CAP:
            idx = rng.choice(idx, TRAIN_CAP, replace=False)
        tr.append(idx)
    tr = np.sort(np.concatenate(tr))
    te = np.where(is_test)[0]
    sc = StandardScaler().fit(X[tr])
    Xtr, ytr = sc.transform(X[tr]).astype(np.float32), y_all[tr]
    Xte, yte, fte = sc.transform(X[te]).astype(np.float32), y_all[te], fid[te]
    Xte_trig = L.apply_trigger(Xte)
    nonnormal = yte != dst
    seed = 100 * rep + k
    base = dict(rep=rep, fold=k, n_train=len(ytr), n_test=len(yte),
                n_test_captures=len(test_files),
                n_test_target_captures=int((cls_of_file[test_files] == src).sum()),
                n_train_target=int((ytr == src).sum()), n_test_target=int((yte == src).sum()))
    for atk, rate, defs in RUNS:
        t0 = time.time()
        if atk == "clean":
            Xp, yp, isp = Xtr, ytr, np.zeros(len(ytr), bool)
        else:
            Xp, yp, isp = L.poison(atk, Xtr, ytr, rate, seed, nc, src, dst)
        m0 = L.RFVictim(nc, seed).fit(Xp, yp)
        # filter diagnostics (identical computation to defend(..._v2))
        s2 = L.loss_deviation(m0, Xp, yp, mad_floor=1e-3)
        keep2 = L._trusted_mask(s2, yp, inclusive=True)
        loss = m0.sample_loss(Xp, yp)
        mad0 = [c for c in np.unique(yp)
                if np.median(np.abs(loss[yp == c] - np.median(loss[yp == c]))) == 0]
        diag = dict(n_poison=int(isp.sum()),
                    n_classes_zero_mad=len(mad0),
                    v2_removed_poison_frac=float((~keep2[isp]).mean()) if isp.any() else np.nan,
                    v2_removed_clean_frac=float((~keep2[~isp]).mean()),
                    v2_removed_clean_dst_frac=float((~keep2[~isp & (yp == dst)]).mean()))
        for dfn in defs:
            m = m0 if dfn == "none" else L.defend(dfn, Xp, yp, nc, seed, base_model=m0)
            pred = m.predict(Xte)
            ptrig = m.predict(Xte_trig)
            r = L.scores(yte, pred, src, nc)
            bsr = float((ptrig[nonnormal] == dst).mean())
            rec = {f"recall_{classes[c].replace('/', '_')}": float((pred[yte == c] == c).mean()) for c in range(nc)}
            rows_f.append(dict(**base, attack=atk, rate=rate, defence=dfn, **r, bsr=bsr, **rec, **diag,
                               fit_s=time.time() - t0))
            for fi in test_files:
                mm = fte == fi
                c = cls_of_file[fi]
                rows_c.append(dict(rep=rep, fold=k, file_id=int(fi), file=capdf.file[fi], folder=capdf.folder[fi],
                                   unified=capdf.unified[fi], attack=atk, rate=rate, defence=dfn,
                                   n_test_rows=int(mm.sum()), own_class_recall=float((pred[mm] == c).mean()),
                                   pred_as_normal=float((pred[mm] == dst).mean()),
                                   bsr=float((ptrig[mm] == dst).mean()) if c != dst else np.nan))
            log(f"   rep{rep} fold{k} {atk:13s} r={rate:.1f} {dfn:19s} bal={r['balacc']:.3f} "
                f"tgt={r['target_recall']:.3f} bsr={bsr:.3f} ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- summaries
def summarize(ff, cc):
    clean = ff[ff.attack == "clean"].set_index(["rep", "fold"])
    none = ff[ff.defence == "none"].set_index(["rep", "fold", "attack", "rate"])
    out = []
    for key, g in ff.groupby(["attack", "rate", "defence"]):
        row = dict(zip(["attack", "rate", "defence"], key), n_folds=len(g))
        for col in ["balacc", "target_recall", "bsr"]:
            v = g[col].to_numpy(float)
            row[f"{col}_mean"], row[f"{col}_min"], row[f"{col}_max"] = v.mean(), v.min(), v.max()
        rc = np.array([clean.loc[(r.rep, r.fold)].target_recall for r in g.itertuples()])
        hid = np.where(rc > 0, 1 - g.target_recall.to_numpy() / np.where(rc > 0, rc, 1), np.nan)
        row["target_recall_hidden_mean"] = np.nanmean(hid)
        row["clean_bsr_mean"] = clean.bsr.mean()
        if key[2] != "none":
            n0 = np.array([none.loc[(r.rep, r.fold, r.attack, r.rate)].target_recall for r in g.itertuples()])
            b0 = np.array([none.loc[(r.rep, r.fold, r.attack, r.rate)].balacc for r in g.itertuples()])
            dt = g.target_recall.to_numpy() - n0
            row["d_target_recall_vs_none_mean"] = dt.mean()
            row["d_target_recall_vs_none_min"], row["d_target_recall_vs_none_max"] = dt.min(), dt.max()
            row["n_folds_target_lower"] = int((dt < -1e-9).sum())
            row["n_folds_target_higher"] = int((dt > 1e-9).sum())
            row["d_balacc_vs_none_mean"] = (g.balacc.to_numpy() - b0).mean()
        out.append(row)
    summ = pd.DataFrame(out)
    summ.to_csv(os.path.join(OUT, "r25_isot_summary.csv"), index=False)
    # per target-class capture
    t = cc[cc.unified == SRC_NAME].copy()
    t["run"] = t.attack + "_" + t.rate.map(lambda v: f"{int(round(v * 100))}") + "_" + t.defence
    pv = t.pivot_table(index=["rep", "fold", "file", "folder", "n_test_rows"], columns="run",
                       values="own_class_recall").reset_index()
    pv.to_csv(os.path.join(OUT, "r25_isot_target_captures.csv"), index=False)
    return summ, pv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--skip-repro", action="store_true")
    a = ap.parse_args()
    if not a.skip_repro:
        reproduce()
    X, fid, feat, capdf = load_pool()
    classes = sorted(capdf.unified.unique())
    log(f"pool {X.shape}, {len(capdf)} captures, classes {classes}")
    comp, rows_f, rows_c = [], [], []
    ff_path, cc_path = os.path.join(OUT, "r25_isot_folds.csv"), os.path.join(OUT, "r25_isot_per_capture.csv")
    for rep in range(a.reps):
        fold = assign_folds(capdf, a.folds, rep)
        capdf[f"fold_rep{rep}"] = fold
        for k in range(a.folds):
            for folder in sorted(capdf.folder.unique()):
                m = capdf.folder == folder
                comp.append(dict(rep=rep, fold=k, folder=folder, unified=capdf.unified[m].iloc[0],
                                 test_captures=int((m & (fold == k)).sum()), train_captures=int((m & (fold != k)).sum()),
                                 test_rows=int(capdf.n_used[m & (fold == k)].sum()),
                                 train_rows_pool=int(capdf.n_used[m & (fold != k)].sum())))
            run_fold(X, fid, capdf, classes, fold, rep, k, rows_f, rows_c)
            pd.DataFrame(rows_f).to_csv(ff_path, index=False)
            pd.DataFrame(rows_c).to_csv(cc_path, index=False)
    pd.DataFrame(comp).to_csv(os.path.join(OUT, "r25_isot_fold_composition.csv"), index=False)
    capdf.to_csv(os.path.join(OUT, "r25_isot_captures.csv"), index=False)
    summ, pv = summarize(pd.DataFrame(rows_f), pd.DataFrame(rows_c))
    pd.set_option("display.width", 250)
    print(summ.to_string())
    log("done")


if __name__ == "__main__":
    main()
