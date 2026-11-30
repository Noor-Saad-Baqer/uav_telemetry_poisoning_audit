# -*- coding: utf-8 -*-
"""Revision 1 (IJIES 20268083) -- shared rebuild of the windowed dataset WITH metadata.

Re-implements poison_core.build_dataset() line for line (same discover order, same
_fuse / _active_mask, same window loop, same RandomState(0) balancing) but also keeps,
for every window: flight, start/end sample index, start/end time, active fraction,
label, and whether it was dropped as a transition window or kept by the balancing.

Nothing in step3/ is modified. The result is checked against the cached datasets that
the published experiments used (experiments/.cache_p3/dataset_<key>.npz).
"""
import os, sys, json, hashlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
STEP3 = os.path.dirname(HERE)
sys.path.insert(0, STEP3)
sys.path.insert(0, os.path.join(STEP3, "experiments"))
import config as CFG          # noqa: E402
import poison_core as P       # noqa: E402

OUT = os.path.join(CFG.RESULTS_DIR, "revision1")
os.makedirs(OUT, exist_ok=True)
NC = CFG.NUM_CLASSES
SP = CFG.CLASSES.index("GPS Spoofing")


def cache_path(label_mode, exclude_leak, normal_ratio):
    """Same key as poison_core._cache_key() for a given setting (no CFG mutation kept)."""
    old = (CFG.LABEL_MODE, CFG.EXCLUDE_LABEL_FEATURES, CFG.NORMAL_RATIO)
    CFG.LABEL_MODE, CFG.EXCLUDE_LABEL_FEATURES, CFG.NORMAL_RATIO = label_mode, exclude_leak, normal_ratio
    try:
        k = P._cache_key()
    finally:
        CFG.LABEL_MODE, CFG.EXCLUDE_LABEL_FEATURES, CFG.NORMAL_RATIO = old
    return os.path.join(CFG.CACHE_DIR, f"dataset_{k}.npz")


def build_with_meta(label_mode="window", exclude_leak=True, want_X=True, keep_signals=False):
    """Returns (X_all, meta_all, sigs, per_flight_signals).

    X_all / meta_all contain EVERY window position, including transition windows
    (status == 'dropped_transition') so that they can be shown in figures.
    """
    tx_base = P._tx_baselines()
    Xs, rows = [], []
    sigs = None
    persig = {}
    for af, cls, paths in P.discover_flights():
        df, sigs = P._fuse(paths)
        active = P._active_mask(df, cls, af, tx_base)
        if exclude_leak:
            sigs = [x for x in sigs if x not in set(CFG.LABEL_LEAK_SIGNALS)]
        A = df[sigs].apply(pd.to_numeric, errors="coerce")
        A = A.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0).values.astype("float64")
        n = len(A)
        ts = df["timestamp"].values.astype("int64")
        if keep_signals:
            persig[f"{af}|{cls}"] = dict(df=df[["timestamp", "vel_pos_innov[3]", "vel_pos_innov[4]",
                                                "rate_tx"]].copy(), active=active.copy())
        if n < CFG.WINDOW:
            continue
        cls_id = CFG.CLASSES.index(cls)
        for wi, st in enumerate(range(0, n - CFG.WINDOW + 1, CFG.STRIDE)):
            frac = float(active[st:st + CFG.WINDOW].mean())
            status = "kept"
            if label_mode == "window":
                lab = cls_id if frac >= CFG.ACTIVE_FRAC else 0
                if 0 < frac < CFG.ACTIVE_FRAC and cls_id != 0:
                    status = "dropped_transition"
            else:
                lab = cls_id
            if want_X:
                Xs.append(P._window_feats(A[st:st + CFG.WINDOW]).astype("float32")
                          if status == "kept" else None)
            rows.append(dict(flight=f"{af}|{cls}", airframe=af, folder_class=cls,
                             pos=wi, start=st, end=st + CFG.WINDOW - 1,
                             t0_us=int(ts[st]), t1_us=int(ts[st + CFG.WINDOW - 1]),
                             flight_t0_us=int(ts[0]), frac=frac, label=int(lab), status=status))
    meta = pd.DataFrame(rows)
    X = None
    if want_X:
        keep = meta.status.values == "kept"
        X = np.asarray([x for x, k in zip(Xs, keep) if k], dtype="float32")
        X = np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    return X, meta, sigs, persig


def balance_select(y, flights, normal_ratio=CFG.NORMAL_RATIO):
    """Exact replica of poison_core.build_dataset lines 241-263; returns sorted indices."""
    counts = np.bincount(y, minlength=NC)
    atk = [c for c in counts[1:] if c > 0]
    cap = int(normal_ratio * min(atk))
    rng = np.random.RandomState(0)
    keep, info = [], {}
    for c in range(NC):
        idx_c = np.where(y == c)[0]
        if len(idx_c) <= cap:
            keep += list(idx_c)
            info[c] = dict(n=len(idx_c), capped=False, share=None, n_flights=None)
            continue
        per_flight = {}
        for i in idx_c:
            per_flight.setdefault(flights[i], []).append(i)
        share = max(1, cap // len(per_flight))
        sub = []
        for fl, idxs in per_flight.items():
            sub += list(rng.permutation(np.array(idxs))[:share])
        keep += sub
        info[c] = dict(n=len(idx_c), capped=True, share=share, n_flights=len(per_flight))
    return np.sort(np.array(keep)), cap, info


def load_reference_sets(verbose=True):
    """Rebuild native + balanced window-mode/no-leak sets with metadata and ASSERT that they
    are identical to the cached arrays used by the published runs and to the paper counts."""
    X_all, meta, sigs, persig = build_with_meta("window", True, want_X=True, keep_signals=True)
    kept = meta[meta.status == "kept"].reset_index(drop=True)
    y = kept.label.values.astype("int64")
    flights = kept.flight.values
    groups = kept.airframe.values
    sel, cap, info = balance_select(y, flights)
    kept["in_balanced"] = False
    kept.loc[sel, "in_balanced"] = True

    # ---- assertions against the paper ----
    assert len(kept) == 38235, f"native windows {len(kept)} != 38235"
    assert int((y == SP).sum()) == 374, f"spoof windows {(y == SP).sum()} != 374"
    assert len(sel) == 2547, f"balanced {len(sel)} != 2547"
    bc = np.bincount(y[sel], minlength=NC).tolist()
    assert bc == [1053, 374, 1120], f"balanced class counts {bc}"

    # ---- assertions against the caches the experiments read ----
    checks = {}
    for nr, tag, Xr, yr, fr in [(None, "native", X_all, y, flights),
                                (3.0, "balanced", X_all[sel], y[sel], flights[sel])]:
        fp = cache_path("window", True, nr)
        if os.path.exists(fp):
            d = np.load(fp, allow_pickle=True)
            ok = (d["X"].shape == Xr.shape and np.array_equal(d["X"], Xr)
                  and np.array_equal(d["y"], yr) and np.array_equal(d["flights"], fr))
            assert ok, f"rebuild differs from cache {fp}"
            checks[tag] = f"identical to {os.path.basename(fp)}"
        else:
            checks[tag] = "cache not present (counts asserted only)"
    if verbose:
        print(">> reproduction checks:", checks)
        print(f">> native {len(kept)} windows, spoof {int((y == SP).sum())}; balanced {len(sel)} {bc}; cap={cap}")
    return dict(X=X_all, meta_all=meta, kept=kept, sel=sel, cap=cap, info=info,
                sigs=sigs, persig=persig, checks=checks)
