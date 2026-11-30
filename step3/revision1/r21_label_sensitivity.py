# -*- coding: utf-8 -*-
"""R2.1 (IJIES 20268083) -- sensitivity of the Rung-5 results to plausible changes of the
GPS-Spoofing label interval.

No independent attack log exists, so the spoofing interval is re-defined in several
plausible ways and the WHOLE Rung-5 pipeline is re-run for each definition, everything
else fixed (window 50 / stride 2, the 70 no-leak features, ACTIVE_FRAC 0.5 with
transition windows dropped, Ping-DoS mask, the NORMAL_RATIO=3 balancing rule with
RandomState(0) -- the cap follows the new spoof count exactly as the published code
would -- LOAO folds, seeds 0-2, RF settings, attacks, detectors).

Variants of the per-sample spoof mask (spoofing flights only; ts = sample timestamps):
  env          published corrected envelope  [start of first excursion, start of last excursion)
  raw          uncorrected standard innovation mask (|vel_pos_innov[3|4]| > 10 m samples)
  raw_pre      raw excursions before the start of the last excursion (= raw mask without the
               post-attack re-convergence spike; labels only the estimator-rejection phase)
  on-2/on+2    envelope onset moved by -2.0 s / +2.0 s
  end-2/end+2  envelope end moved by -2.0 s / +2.0 s
  shrink       onset +2 s and end -2 s ;  grow: onset -2 s and end +2 s
  incl_spike   envelope end = end of the last excursion (includes re-convergence spike)

Per variant x held-out airframe x seed: clean RF (train_sklearn, as p3_clean_baseline),
clean-model BSR, targeted flip 20 % (train_victim, as p3_damage_curve), backdoor 20 % BSR,
and detection AUCs of the 5 detectors for the 4 attacks at 20 % (as p3_detection).
Test metrics are computed against the variant's own labels ("own") AND against the
published labelled test windows ("pub", same airframe, published Rung-5 windows/labels,
standardised with the variant's training scaler).  Detection AUCs are training-side
(vs the poison mask of the variant's own training set) => own labels only.

The env variant must reproduce the published dataset and every published number (asserted).
Outputs -> results/cases/poison_w50/revision1/r21_* ; cache -> revision1/_cache_r21
"""
import os, sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r1_common import CFG, P, OUT, SP, NC, balance_select  # noqa: E402
import attacks as A      # noqa: E402
import detectors as D    # noqa: E402

RES = CFG.RESULTS_DIR
CACHE = os.path.join(OUT, "_cache_r21")
os.makedirs(CACHE, exist_ok=True)
W, ST = CFG.WINDOW, CFG.STRIDE
SEEDS = CFG.SEEDS[:3]
RATE = 0.20
ATTACKS = CFG.ATTACKS
DETS = CFG.DETECTORS
TOL = 1e-12
D2 = 2_000_000                                   # 2.0 s in microseconds
VARIANTS = ["env", "raw", "raw_pre", "on-2", "on+2", "end-2", "end+2", "shrink", "grow", "incl_spike"]
if os.environ.get("R21_SMOKE") == "1":
    VARIANTS, SEEDS = ["env", "raw"], [0]


# ------------------------------------------------------------------ all window positions, once
def build_allpos():
    fp = os.path.join(CACHE, "allpos_features.npz")
    if os.path.exists(fp):
        d = np.load(fp, allow_pickle=True)
        return d["X"], pd.DataFrame(d["meta"].tolist()), d["spoof"].item()
    tx_base = P._tx_baselines()
    Xs, rows, spoof = [], [], {}
    thr = np.log1p(CFG.SPOOF_INNOV_THR) if CFG.LOG_SCALE_INNOV else CFG.SPOOF_INNOV_THR
    for af, cls, paths in P.discover_flights():
        df, sigs = P._fuse(paths)
        active = P._active_mask(df, cls, af, tx_base)          # published mask
        sigs = [x for x in sigs if x not in set(CFG.LABEL_LEAK_SIGNALS)]
        Am = df[sigs].apply(pd.to_numeric, errors="coerce")
        Am = Am.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0).values.astype("float64")
        n = len(Am)
        if n < W:
            continue
        fl = f"{af}|{cls}"
        if cls == "GPS Spoofing":
            a = df[["vel_pos_innov[3]", "vel_pos_innov[4]"]].abs().max(axis=1).values
            spoof[fl] = dict(raw=(a > thr), ts=df["timestamp"].values.astype("int64"), pub=active.copy())
        cs = np.r_[0, np.cumsum(active.astype(int))]
        for wi, s in enumerate(range(0, n - W + 1, ST)):
            Xs.append(P._window_feats(Am[s:s + W]).astype("float32"))
            rows.append(dict(flight=fl, airframe=af, cls=cls, pos=wi, start=s, frac_pub=(cs[s + W] - cs[s]) / W))
    X = np.asarray(Xs, dtype="float32")
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    meta = pd.DataFrame(rows)
    np.savez_compressed(fp, X=X, meta=np.array(meta.to_dict("records"), dtype=object),
                        spoof=np.array(spoof, dtype=object))
    return X, meta, spoof


def spoof_mask(info, v):
    raw, ts = info["raw"], info["ts"]
    n = len(raw)
    if v == "raw":
        return raw.copy()
    idx = np.flatnonzero(raw)
    starts = idx[np.r_[True, np.diff(idx) > 1]]
    on = starts[0]
    off = starts[-1] if starts.size > 1 else idx[-1] + 1          # exclusive end (published rule)
    if v == "raw_pre":
        m = raw.copy(); m[off:] = False
        return m
    if v == "incl_spike":
        off = idx[-1] + 1

    def sh(i, d):                                                 # move a boundary by d microseconds
        t = ts[min(i, n - 1)] + d if i < n else ts[-1] + d
        return int(np.searchsorted(ts, t, "left"))
    if v in ("on-2", "grow"):
        on = sh(on, -D2)
    if v in ("on+2", "shrink"):
        on = sh(on, +D2)
    if v in ("end-2", "shrink"):
        off = sh(off, -D2)
    if v in ("end+2", "grow"):
        off = sh(off, +D2)
    m = np.zeros(n, dtype=bool)
    m[on:off] = True
    return m


def variant_dataset(v, Xall, meta, spoof):
    frac = meta.frac_pub.values.copy()
    bounds = {}
    for fl, info in spoof.items():
        m = spoof_mask(info, v)
        if v == "env":
            assert np.array_equal(m, info["pub"]), fl
        cs = np.r_[0, np.cumsum(m.astype(int))]
        rows = np.where(meta.flight.values == fl)[0]
        st = meta.start.values[rows]
        frac[rows] = (cs[st + W] - cs[st]) / W
        on = np.flatnonzero(m)
        bounds[fl] = dict(active_samples=int(m.sum()),
                          on_s=float((info["ts"][on[0]] - info["ts"][0]) / 1e6) if on.size else float("nan"),
                          off_s=float((info["ts"][on[-1]] - info["ts"][0]) / 1e6) if on.size else float("nan"))
    cls_id = np.array([CFG.CLASSES.index(c) for c in meta.cls.values])
    lab = np.where(frac >= CFG.ACTIVE_FRAC, cls_id, 0)
    keep = ~((frac > 0) & (frac < CFG.ACTIVE_FRAC) & (cls_id != 0))
    ki = np.where(keep)[0]
    y = lab[ki].astype("int64")
    fls = meta.flight.values[ki]
    sel, cap, _ = balance_select(y, fls)
    rows = ki[sel]
    return dict(X=Xall[rows], y=y[sel], flights=fls[sel], groups=meta.airframe.values[rows],
                rows=rows, native_spoof=int((y == SP).sum()), native_n=len(ki), cap=cap,
                lab_all=lab, keep_all=keep, bounds=bounds)


# ------------------------------------------------------------------ build + reproduce
t0 = time.time()
Xall, meta, spoof = build_allpos()
assert len(meta) == 42397, len(meta)
print(f">> all window positions: {Xall.shape}  ({time.time() - t0:.0f}s)", flush=True)
X0, y0, g0, f0, _ = P.build_dataset(verbose=False)
VD = {}
for v in VARIANTS:
    VD[v] = variant_dataset(v, Xall, meta, spoof)
pub = VD["env"]
assert pub["native_n"] == 38235 and pub["native_spoof"] == 374
assert np.array_equal(pub["X"], X0) and np.array_equal(pub["y"], y0) and np.array_equal(pub["flights"], f0) \
    and np.array_equal(pub["groups"], g0), "env variant != published Rung-5 dataset"
print(">> env variant == published Rung-5 dataset (X, y, flights, groups identical)", flush=True)

# window-level label accounting
wrows = []
pub_sp = set(np.where((pub["lab_all"] == SP) & pub["keep_all"])[0])
for v in VARIANTS:
    d = VD[v]
    vs = set(np.where((d["lab_all"] == SP) & d["keep_all"])[0])
    bc = np.bincount(d["y"], minlength=NC)
    for af in sorted(set(meta.airframe.values[meta.cls.values == "GPS Spoofing"])):
        fl = f"{af}|GPS Spoofing"
        m_af = meta.flight.values == fl
        wrows.append(dict(variant=v, airframe=af, active_samples=d["bounds"][fl]["active_samples"],
                          first_active_s=d["bounds"][fl]["on_s"], last_active_s=d["bounds"][fl]["off_s"],
                          spoof_windows=int(((d["lab_all"] == SP) & d["keep_all"] & m_af).sum()),
                          dropped_transition=int((~d["keep_all"] & m_af).sum()),
                          spoof_windows_in_balanced=int((d["y"] == SP)[d["flights"] == fl].sum())))
    wrows.append(dict(variant=v, airframe="ALL", spoof_windows=d["native_spoof"],
                      spoof_windows_in_balanced=int(bc[SP]), balanced_total=int(len(d["y"])),
                      balanced_counts=";".join(map(str, bc)), cap=d["cap"], native_kept=d["native_n"],
                      jaccard_vs_published_spoof=len(vs & pub_sp) / max(1, len(vs | pub_sp)),
                      published_spoof_still_spoof=len(vs & pub_sp), new_spoof_not_in_published=len(vs - pub_sp)))
WV = pd.DataFrame(wrows)
WV.to_csv(os.path.join(OUT, "r21_variant_windows.csv"), index=False)
print(WV[WV.airframe == "ALL"].to_string(), flush=True)

pub_cln = pd.read_csv(os.path.join(RES, "p3_clean_baseline.csv")); pub_cln = pub_cln[pub_cln.model == "rf"]
pub_dmg = pd.read_csv(os.path.join(RES, "p3_damage_curve.csv"))
pub_det = pd.read_csv(os.path.join(RES, "p3_detection.csv"))


def evals(pred_fn, Xo, yo, Xp_, yp_, tag):
    out = {}
    for k, (Xe, ye) in (("own", (Xo, yo)), ("pub", (Xp_, yp_))):
        r = P.evaluate(ye, pred_fn(Xe))
        out[f"{tag}_balacc_{k}"] = r["balacc"]; out[f"{tag}_recall_{k}"] = r["spoof_recall"]
    return out


rows, drows = [], []
njob = len(VARIANTS) * len(CFG.TEST_AIRFRAMES) * len(SEEDS); job = 0
for v in VARIANTS:
    d = VD[v]
    for af in CFG.TEST_AIRFRAMES:
        tr = np.where(d["groups"] != af)[0]; te = np.where(d["groups"] == af)[0]
        tep = np.where(pub["groups"] == af)[0]
        sc = P.fit_scaler(d["X"][tr])
        Xtr, ytr = P.apply_scaler(sc, d["X"][tr]), d["y"][tr]
        Xte, yte = P.apply_scaler(sc, d["X"][te]), d["y"][te]
        Xpb, ypb = P.apply_scaler(sc, pub["X"][tep]), pub["y"][tep]
        for s in SEEDS:
            job += 1
            cp = os.path.join(CACHE, f"{v}_{af}_{s}.json")
            if os.path.exists(cp):
                with open(cp, encoding="utf-8") as fh:
                    J = json.load(fh)
            else:
                J = dict(n_train=len(tr), n_test=len(te), n_test_spoof=int((yte == SP).sum()),
                         n_train_spoof=int((ytr == SP).sum()))
                m = P.train_sklearn("rf", Xtr, ytr, s)
                J.update(evals(m.predict, Xte, yte, Xpb, ypb, "clean"))
                J["clean_bsr_own"] = A.backdoor_asr(m.predict, Xte, yte)
                J["clean_bsr_pub"] = A.backdoor_asr(m.predict, Xpb, ypb)
                det = {}
                for atk in ATTACKS:
                    Xp, yp, mask = A.poison(atk, Xtr, ytr, RATE, seed=s)
                    vic, _ = P.train_victim(Xp, yp, seed=s)
                    for dn in DETS:
                        try:
                            det[f"{atk}|{dn}"] = D.detection_auc(D.detect(dn, Xp, yp, model=vic, seed=s), mask)
                        except Exception:
                            det[f"{atk}|{dn}"] = float("nan")
                    pf = lambda Z, vic=vic: P.predict(vic, Z)
                    if atk == "targeted_flip":
                        J.update(evals(pf, Xte, yte, Xpb, ypb, "tf20"))
                    if atk == "backdoor":
                        J.update(evals(pf, Xte, yte, Xpb, ypb, "bd20"))
                        J["bd20_bsr_own"] = A.backdoor_asr(pf, Xte, yte)
                        J["bd20_bsr_pub"] = A.backdoor_asr(pf, Xpb, ypb)
                J["det"] = det
                with open(cp + ".tmp", "w", encoding="utf-8") as fh:
                    json.dump(J, fh)
                os.replace(cp + ".tmp", cp)
            det = J.pop("det")
            if v == "env":       # ---- reproduce published numbers exactly
                pc = pub_cln[(pub_cln.fold == af) & (pub_cln.seed == s)].iloc[0]
                assert abs(J["clean_balacc_own"] - pc.balacc) <= TOL and abs(J["clean_recall_own"] - pc.spoof_recall) <= TOL
                assert J["clean_balacc_own"] == J["clean_balacc_pub"]
                for atk, col, key in (("targeted_flip", "spoof_recall", "tf20_recall_own"),
                                      ("targeted_flip", "balacc", "tf20_balacc_own"),
                                      ("backdoor", "asr", "bd20_bsr_own")):
                    pdm = pub_dmg[(pub_dmg.attack == atk) & np.isclose(pub_dmg.rate, RATE) &
                                  (pub_dmg.fold == af) & (pub_dmg.seed == s)].iloc[0]
                    assert abs(J[key] - pdm[col]) <= TOL, (key, J[key], pdm[col])
                for k, a in det.items():
                    atk, dn = k.split("|")
                    pa = pub_det[(pub_det.attack == atk) & np.isclose(pub_det.rate, RATE) & (pub_det.fold == af)
                                 & (pub_det.seed == s) & (pub_det.detector == dn)].auc.iloc[0]
                    assert (np.isnan(a) and np.isnan(pa)) or abs(a - pa) <= TOL, (k, a, pa)
            rows.append(dict(variant=v, fold=af, seed=s, **J))
            for k, a in det.items():
                atk, dn = k.split("|")
                drows.append(dict(variant=v, fold=af, seed=s, attack=atk, detector=dn, auc=a))
            print(f"   [{job}/{njob}] {v} {af} s{s}  {time.time() - t0:.0f}s", flush=True)
print(">> env variant: clean BA/recall, TF-20 recall, BD-20 BSR and all 20 detection AUCs per run "
      "equal the published CSVs", flush=True)

RU = pd.DataFrame(rows); DT = pd.DataFrame(drows)
RU.to_csv(os.path.join(OUT, "r21_runs.csv"), index=False)
DT.to_csv(os.path.join(OUT, "r21_detection_runs.csv"), index=False)

MET = ["clean_balacc_own", "clean_recall_own", "clean_balacc_pub", "clean_recall_pub",
       "clean_bsr_own", "clean_bsr_pub", "tf20_recall_own", "tf20_recall_pub", "tf20_balacc_own",
       "tf20_balacc_pub", "bd20_bsr_own", "bd20_bsr_pub", "bd20_recall_own", "bd20_recall_pub"]
fm = RU.groupby(["variant", "fold"])[MET].mean()
summ = []
for v in VARIANTS:
    r = dict(variant=v)
    for mtr in MET:
        f = fm.loc[v][mtr]
        e = fm.loc["env"][mtr]
        r[mtr] = float(RU[RU.variant == v][mtr].mean())
        r[mtr + "_min"] = float(f.min()); r[mtr + "_max"] = float(f.max())
        r[mtr + "_nfold_lower_than_env"] = int((f < e - 1e-12).sum())
        r[mtr + "_nfold_higher_than_env"] = int((f > e + 1e-12).sum())
    summ.append(r)
SU = pd.DataFrame(summ)
SU.to_csv(os.path.join(OUT, "r21_summary.csv"), index=False)

dfm = DT.groupby(["variant", "attack", "detector", "fold"]).auc.mean()
ds = []
for (v, atk, dn), g in DT.groupby(["variant", "attack", "detector"]):
    f = dfm.loc[(v, atk, dn)]
    e = dfm.loc[("env", atk, dn)]
    ds.append(dict(variant=v, attack=atk, detector=dn, auc=float(g.auc.mean()), fold_min=float(f.min()),
                   fold_max=float(f.max()), n_folds_gt_0_5=int((f > 0.5).sum()),
                   n_folds_same_side_as_env=int(((f > 0.5) == (e > 0.5)).sum())))
DS = pd.DataFrame(ds)
DS.to_csv(os.path.join(OUT, "r21_detection_summary.csv"), index=False)
with open(os.path.join(OUT, "r21_summary.json"), "w") as fh:
    json.dump(dict(variants=VARIANTS, reproduction="env variant reproduces the published Rung-5 dataset and "
                   "p3_clean_baseline (rf), p3_damage_curve (TF/BD 0.2) and p3_detection (0.2) exactly",
                   env_clean_balacc=float(RU[RU.variant == "env"].clean_balacc_own.mean()),
                   env_clean_recall=float(RU[RU.variant == "env"].clean_recall_own.mean())), fh, indent=2)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 200); pd.set_option("display.max_rows", 500)
cols = ["variant"] + [c for c in SU.columns if c != "variant" and not c.endswith(("_min", "_max")) and "nfold" not in c]
print(SU[cols].round(3).to_string())
print(DS.pivot_table(index=["attack", "detector"], columns="variant", values="auc").round(3).to_string())
print(DS.pivot_table(index=["attack", "detector"], columns="variant", values="n_folds_gt_0_5").to_string())
print(f"done in {time.time() - t0:.0f}s")
