# -*- coding: utf-8 -*-
"""R1.7 -- (a) Rung-2 temporal split: where the cut is, and how many train/test window pairs
share raw samples; (b) k-NN self-neighbour handling vs exact duplicate feature vectors;
(c) RF latent representation, OOB loss and zero-MAD occurrences in the actual fold data.

Outputs (results/cases/poison_w50/revision1/):
  r1_7_rung2_cut_per_flight.csv, r1_7_split_overlap.csv, r1_7_knn_duplicates.csv,
  r1_7_loss_mad.csv, r1_7_summary.json
"""
import os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r1_common import (CFG, P, OUT, SP, NC, build_with_meta, cache_path,  # noqa: E402
                       load_reference_sets)
import attacks as A  # noqa: E402
import detectors as D  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

W = CFG.WINDOW
summary = {}


def overlap_pairs(meta, tr, te):
    """number of (train, test) window pairs from the same flight sharing >=1 raw sample,
    number of test windows with >=1 such partner, and min start distance (samples)."""
    pairs = 0; te_hit = 0; min_gap = None
    for fl in np.unique(meta.flight.values[te]):
        s_tr = np.sort(meta.start.values[tr][meta.flight.values[tr] == fl])
        s_te = meta.start.values[te][meta.flight.values[te] == fl]
        if len(s_tr) == 0:
            continue
        lo = np.searchsorted(s_tr, s_te - (W - 1), "left")
        hi = np.searchsorted(s_tr, s_te + (W - 1), "right")
        c = hi - lo
        pairs += int(c.sum()); te_hit += int((c > 0).sum())
        j = np.clip(np.searchsorted(s_tr, s_te), 1, len(s_tr) - 1)
        g = np.minimum(np.abs(s_te - s_tr[j - 1]), np.abs(s_tr[j] - s_te)).min()
        min_gap = g if min_gap is None else min(min_gap, g)
    return pairs, te_hit, (int(min_gap) if min_gap is not None else None)


def temporal(flights, frac=0.7, gap=W // CFG.STRIDE):
    tr, te, cuts = [], [], []
    for fl in np.unique(flights):                  # identical to protocol_ladder.py:50-54
        idx = np.where(flights == fl)[0]
        cut = int(frac * len(idx))
        tr += list(idx[:cut]); te += list(idx[cut + gap:])
        cuts.append((fl, idx, cut))
    return np.array(tr), np.array(te), cuts


# =================================================================== (a) Rung 2
_, mf, _, _ = build_with_meta("flight", False, want_X=False)
mf = mf.reset_index(drop=True)
assert len(mf) == 42397, len(mf)
fp = cache_path("flight", False, CFG.NORMAL_RATIO)
if os.path.exists(fp):
    d = np.load(fp, allow_pickle=True)
    assert np.array_equal(d["flights"], mf.flight.values) and np.array_equal(d["y"], mf.label.values)
    summary["rung2_cache_check"] = f"flights/y identical to {os.path.basename(fp)}"
fl = mf.flight.values
tr, te, cuts = temporal(fl)
rows = []
for f, idx, cut in cuts:
    m = mf.iloc[idx]
    t0 = m.flight_t0_us.values[0]
    rows.append(dict(flight=f, windows=len(idx), cut_index=cut, train_windows=cut,
                     purged_windows=min(W // CFG.STRIDE, len(idx) - cut),
                     test_windows=max(0, len(idx) - cut - W // CFG.STRIDE),
                     last_train_window_samples=f"{m.start.values[cut-1]}-{m.end.values[cut-1]}",
                     first_test_window_samples=f"{m.start.values[cut+25]}-{m.end.values[cut+25]}",
                     last_train_sample_time_s=round((m.t1_us.values[cut - 1] - t0) / 1e6, 2),
                     first_test_sample_time_s=round((m.t0_us.values[cut + 25] - t0) / 1e6, 2),
                     unused_raw_samples_between=int(m.start.values[cut + 25] - m.end.values[cut - 1] - 1)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "r1_7_rung2_cut_per_flight.csv"), index=False)

ov = []
p, h, g = overlap_pairs(mf, tr, te)
ov.append(dict(split="Rung 2 temporal (flight labels, 42,397 windows)", n_train=len(tr), n_test=len(te),
               overlapping_pairs=p, test_windows_with_overlap=h, min_start_distance_samples=g))
# the same check with NO purge gap, to show what the gap removes
tr0, te0, _ = temporal(fl, gap=0)
p, h, g = overlap_pairs(mf, tr0, te0)
ov.append(dict(split="(counterfactual) Rung 2 without the 25-window purge", n_train=len(tr0), n_test=len(te0),
               overlapping_pairs=p, test_windows_with_overlap=h, min_start_distance_samples=g))
# Rung 1 random split (protocol_ladder.py:44-47), same data, seeds 0-2
for s in (0, 1, 2):
    a, b = train_test_split(np.arange(len(mf)), test_size=.3, stratify=mf.label.values, random_state=s)
    p, h, g = overlap_pairs(mf, a, b)
    ov.append(dict(split=f"Rung 1 random split seed {s}", n_train=len(a), n_test=len(b),
                   overlapping_pairs=p, test_windows_with_overlap=h, min_start_distance_samples=g))

# poison_core.temporal_folds on the Rung-5 (window-label, balanced) set -- secondary protocol
R = load_reference_sets(verbose=False)
kept, sel = R["kept"], R["sel"]
kb = kept.iloc[sel].reset_index(drop=True)
a, b = [x for x in P.temporal_folds(kb.flight.values)[0][1:]]
p, h, g = overlap_pairs(kb, a, b)
ov.append(dict(split="poison_core.temporal_folds on balanced Rung-5 set (P3_PROTOCOL=temporal)",
               n_train=len(a), n_test=len(b), overlapping_pairs=p, test_windows_with_overlap=h,
               min_start_distance_samples=g))
# LOAO: different airframes never share samples (sanity)
for af, a, b in P.loao_folds(kb.airframe.values):
    p, h, g = overlap_pairs(kb, a, b)
    ov.append(dict(split=f"LOAO {af} (balanced)", n_train=len(a), n_test=len(b),
                   overlapping_pairs=p, test_windows_with_overlap=h, min_start_distance_samples=g))
OV = pd.DataFrame(ov)
OV.to_csv(os.path.join(OUT, "r1_7_split_overlap.csv"), index=False)
print(OV.to_string())

# =================================================================== (b) k-NN duplicates
X = R["X"][sel]; y = kb.label.values.astype("int64"); groups = kb.airframe.values
dup_rows, mad_rows = [], []
k = CFG.KNN_K
for af, trn, tst in P.loao_folds(groups):
    sc = P.fit_scaler(X[trn]); Xtr = P.apply_scaler(sc, X[trn]); ytr = y[trn]
    sets = [("clean", Xtr, ytr)]
    for atk in CFG.ATTACKS:
        Xp, yp, _ = A.poison(atk, Xtr, ytr, 0.2, seed=0)
        sets.append((f"{atk}@0.2 seed0", Xp, yp))
    for tag, Xs, ys in sets:
        _, inv, cnts = np.unique(Xs, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        in_dup = cnts[inv] > 1
        kk = min(k, max(2, len(ys) - 1))
        dist, idx = NearestNeighbors(n_neighbors=kk + 1).fit(Xs).kneighbors(Xs)
        ii = np.arange(len(ys))
        first_not_self = idx[:, 0] != ii
        self_kept = (idx[:, 1:] == ii[:, None]).any(1)        # self survives the [:,1:] drop
        zero_d_others = ((dist[:, 1:] == 0) & (idx[:, 1:] != ii[:, None])).sum(1)
        dup_rows.append(dict(fold=af, train_set=tag, n_train=len(ys),
                             distinct_vectors=int(len(cnts)),
                             windows_in_duplicate_groups=int(in_dup.sum()),
                             duplicate_groups=int((cnts > 1).sum()),
                             largest_group=int(cnts.max()),
                             dup_groups_with_mixed_labels=int(sum(
                                 len(set(ys[inv == gidx])) > 1 for gidx in np.flatnonzero(cnts > 1))),
                             first_neighbour_not_self=int(first_not_self.sum()),
                             self_retained_after_drop=int(self_kept.sum()),
                             rows_with_zero_distance_other_neighbours=int((zero_d_others > 0).sum())))
    # ---------------- (c) RF latent + OOB loss + MAD
    for tag, Xs, ys in sets:
        vic, _ = P.train_victim(Xs, ys, seed=0)
        oob = vic._oob
        L = P.per_sample_loss(vic, Xs, ys)
        Z = P.latent_feats(vic, Xs)
        for c in np.unique(ys):
            m = ys == c
            med = np.median(L[m]); mad = np.median(np.abs(L[m] - med))
            mad_rows.append(dict(fold=af, train_set=tag, cls=CFG.CLASSES[c], n=int(m.sum()),
                                 median_loss=float(med), mad=float(mad), mad_is_zero=bool(mad == 0),
                                 frac_loss_exactly_zero=float((L[m] == 0).mean()),
                                 frac_scores_inf_like=float(((np.abs(L[m] - med) / (mad + 1e-9)) > 1e6).mean()),
                                 oob_rows_nan=int(np.isnan(oob).any(1).sum()),
                                 latent_dim=int(Z.shape[1]),
                                 total_leaves=int(vic._enc.transform(vic.rf.apply(Xs[:1])).shape[1])))
DU = pd.DataFrame(dup_rows); DU.to_csv(os.path.join(OUT, "r1_7_knn_duplicates.csv"), index=False)
MA = pd.DataFrame(mad_rows); MA.to_csv(os.path.join(OUT, "r1_7_loss_mad.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(DU.to_string()); print(MA.to_string())
summary["rung2_overlap_pairs"] = int(OV.overlapping_pairs.iloc[0])
with open(os.path.join(OUT, "r1_7_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
