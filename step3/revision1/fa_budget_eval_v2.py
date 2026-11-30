# -*- coding: utf-8 -*-
# =====================================================================
#  Revision 1 — false-alarm-budget operating points under alternative
#  event definitions (reviewer R1.2, R2.4). Copy-and-extend of
#  step3/fa_budget_eval.py (unchanged); same protocol:
#    thresholds t in {0, 0.005, ..., 0.995}; deployable t chosen by inner
#    leave-one-airframe-out over the five training airframes (RF refit on
#    four, scored on the fifth): highest pooled inner recall whose pooled
#    inner false events/h <= budget (ties -> larger t); oracle = chosen on
#    the test airframe. False events are counted with the SAME rule in the
#    inner selection and on the test airframe.
#
#  Step A  rule 'pub10_start' (start times, gap 10 s) must reproduce every
#          row of p3_fa_budget.csv and, at 2 events/h, recall 0.717
#          (0.544-0.831), 12/12 within budget, 0.22 events/h, attack raised
#          in every run, delay 1.9 s.  Stops otherwise.
#  Step B  same protocol with the end-time rules of ev2_common.RULES
#          (main: gap9.6), plus delays, tails and alarm time.
#
#  Run:  python step3/revision1/fa_budget_eval_v2.py   (after fa_event_eval_v2.py)
#  Out:  step3/results/cases/poison_w50/revision1/fa_budget_v2_runs.csv,
#        fa_budget_v2_airframe.csv, fa_budget_v2_summary.csv, _inner_proba.npz
# =====================================================================
import os, sys, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ev2_common import *          # noqa: F401,F403
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

SEEDS = [0, 1, 2]
BUDGETS = [0.5, 1.0, 2.0, 5.0, 10.0]
GRID = np.round(np.arange(0.0, 1.0, 0.005), 3)
RULES_B = ["pub10_start", "gap9.6", "share_idx", "gap10", "adjacent", "b2b_0.6", "gap30"]

X, y, g, f, names = P.build_dataset(verbose=False)
W, ATTACK, FLIGHT_H = build_index()
assert len(W) == len(y) and (W.y.values == y).all() and (W.flight.values == f).all(), "replay mismatch"
S = Stream(W, y)
assert (S.OV == (y == SP)).all()


def rf_proba(seed, tr, te):
    sc = StandardScaler().fit(X[tr])
    m = RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=seed).fit(sc.transform(X[tr]), y[tr])
    return m.predict_proba(sc.transform(X[te]))[:, SP].astype("float64")


def load_cache(name):
    p = os.path.join(OUT_DIR, name)
    return dict(np.load(p)) if os.path.exists(p) else {}


outer = load_cache("_outer_proba.npz")
inner = load_cache("_inner_proba.npz")
t0 = time.time()
for af, tr, te in P.loao_folds(g):
    if SP not in set(y[te]):
        continue
    for seed in SEEDS:
        k = f"{af}|{seed}"
        if k not in outer or outer[k].size != te.size:
            outer[k] = rf_proba(seed, tr, te)
        for a in sorted(set(g[tr])):
            ki = f"{af}|{seed}|{a}"
            itr, ite = tr[g[tr] != a], tr[g[tr] == a]
            if ki not in inner or inner[ki].size != ite.size:
                inner[ki] = rf_proba(seed, itr, ite)
        np.savez_compressed(os.path.join(OUT_DIR, "_inner_proba.npz"), **inner)     # incremental (low-memory machine)
        print(f"   probabilities {af:15s} seed={seed} ready ({time.time() - t0:.0f} s)", flush=True)


def fast_fe(idx, alarm, rule):
    ev = S.events(idx, alarm, rule, truth="label" if rule == "pub10_start" else "overlap")
    return int((~ev["true"]).sum())


def sweep_inner(idx, p, rule):
    pos = (y[idx] == SP); out = np.zeros((len(GRID), 2))
    for j, t in enumerate(GRID):
        al = p > t
        out[j] = (int((al & pos).sum()) / max(1, pos.sum()), fast_fe(idx, al, rule))
    return out                                            # recall, false events


def sweep_outer(idx, p, rule, hours):
    pos = (y[idx] == SP); first_sp = idx[pos].min(); out = []
    for t in GRID:
        al = p > t
        ev = S.events(idx, al, rule, truth="label" if rule == "pub10_start" else "overlap")
        met = event_metrics(S, ev, idx, ATTACK, hours)
        tp = int((al & pos).sum())
        a = idx[al]; sp_al = a[y[a] == SP]
        d_pub = (S.TS[sp_al].min() - S.TS[first_sp]) if sp_al.size else np.nan   # fa_budget_eval.py definition
        out.append(dict(recall=tp / max(1, pos.sum()), false_events=met["n_false_events"],
                        detected=met["detected"], delay_s=d_pub, delay_onset_end_s=met["delay_onset_end_s"],
                        precision=tp / al.sum() if al.any() else np.nan, tail_s=met["tail_s"],
                        fa_time_s_per_h=met["fa_time_s_per_h"], false_event_time_s_per_h=met["false_event_time_s_per_h"]))
    return pd.DataFrame(out)


rows = []
for af, tr, te in P.loao_folds(g):
    if SP not in set(y[te]):
        continue
    hours_te = len(te) * SEC_PER_WINDOW / 3600.0
    for seed in SEEDS:
        p_te = outer[f"{af}|{seed}"]
        for rule in RULES_B:
            St = sweep_outer(te, p_te, rule, hours_te)
            inner_fe = np.zeros(len(GRID)); inner_tp = np.zeros(len(GRID)); inner_pos = 0; inner_h = 0.0
            for a in sorted(set(g[tr])):
                ite = tr[g[tr] == a]
                Si = sweep_inner(ite, inner[f"{af}|{seed}|{a}"], rule)
                npos = int((y[ite] == SP).sum())
                inner_fe += Si[:, 1]; inner_tp += Si[:, 0] * npos; inner_pos += npos
                inner_h += len(ite) * SEC_PER_WINDOW / 3600.0
            inner_rec = inner_tp / max(1, inner_pos); inner_fah = inner_fe / inner_h
            fah_te = St.false_events.values / hours_te
            for B in BUDGETS:
                ch = {}
                ok = np.flatnonzero(inner_fah <= B)
                ch["deployable"] = ok[np.lexsort((-GRID[ok], -inner_rec[ok]))[0]] if ok.size else len(GRID) - 1
                ok = np.flatnonzero(fah_te <= B)
                ch["oracle"] = ok[np.lexsort((-GRID[ok], -St.recall.values[ok]))[0]] if ok.size else len(GRID) - 1
                for meth, k in ch.items():
                    s = St.iloc[k]
                    rows.append(dict(rule=rule, budget=B, method=meth, fold=af, airframe=AF_SHORT[af], seed=seed,
                                     threshold=GRID[k], recall=s.recall, false_events=int(s.false_events),
                                     fa_events_per_hour=s.false_events / hours_te,
                                     within_budget=int(s.false_events / hours_te <= B),
                                     attack_detected=int(s.detected),
                                     delay_s=s.delay_s if s.detected else np.nan,
                                     delay_onset_end_s=s.delay_onset_end_s if s.detected else np.nan,
                                     tail_s=s.tail_s, fa_time_s_per_h=s.fa_time_s_per_h,
                                     false_event_time_s_per_h=s.false_event_time_s_per_h,
                                     precision=s.precision, hours=hours_te,
                                     inner_recall=inner_rec[k] if meth == "deployable" else np.nan,
                                     inner_fa_per_hour=inner_fah[k] if meth == "deployable" else np.nan))
        print(f"   {af:15s} seed={seed} swept ({time.time() - t0:.0f} s)", flush=True)

D = pd.DataFrame(rows)
# ---------------- Step A: reproduce p3_fa_budget.csv ----------------
ref = pd.read_csv(os.path.join(CFG.RESULTS_DIR, "p3_fa_budget.csv"))
mine = D[D.rule == "pub10_start"].merge(ref, on=["budget", "method", "fold", "seed"], suffixes=("", "_ref"))
assert len(mine) == len(ref) == 120, (len(mine), len(ref))
bad = []
for c in ("threshold", "recall", "false_events", "attack_detected", "within_budget", "precision", "inner_recall", "inner_fa_per_hour"):
    a, b = mine[c].astype(float).values, mine[c + "_ref"].astype(float).values
    if not np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9), atol=1e-9):
        bad.append(c)
a, b = mine.delay_s.values, mine.delay_s_ref.values
if not np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9), atol=1e-6):
    bad.append("delay_s")
if bad:
    sys.exit(f"!! p3_fa_budget.csv not reproduced in columns {bad} — stopping")
d2 = D[(D.rule == "pub10_start") & (D.method == "deployable") & (D.budget == 2.0)]
pa = d2.groupby("fold").recall.mean()
checks = {"recall 0.717": round(pa.mean(), 3) == 0.717,
          "(0.544-0.831)": (round(pa.min(), 3), round(pa.max(), 3)) == (0.544, 0.831),
          "12/12 within": d2.within_budget.sum() == 12,
          "0.22 events/h": round(d2.fa_events_per_hour.mean(), 2) == 0.22,
          "raised every run": d2.attack_detected.sum() == 12,
          "delay 1.9 s": round(d2.delay_s.mean(), 1) == 1.9}
for k, v in checks.items():
    print(f"   reproduce {k:20s} {'OK' if v else 'FAIL'}", flush=True)
if not all(checks.values()):
    sys.exit("!! published budget numbers not reproduced — stopping")
print(">> Step A: all 120 rows of p3_fa_budget.csv and the 2/h numbers reproduced", flush=True)

D.to_csv(os.path.join(OUT_DIR, "fa_budget_v2_runs.csv"), index=False)
C = ["threshold", "recall", "fa_events_per_hour", "within_budget", "attack_detected", "delay_s",
     "delay_onset_end_s", "tail_s", "fa_time_s_per_h", "false_event_time_s_per_h"]
AFm = D.groupby(["rule", "method", "budget", "fold", "airframe"])[C].mean().reset_index()
AFm["within_runs"] = D.groupby(["rule", "method", "budget", "fold"]).within_budget.sum().values
AFm["detected_runs"] = D.groupby(["rule", "method", "budget", "fold"]).attack_detected.sum().values
AFm.to_csv(os.path.join(OUT_DIR, "fa_budget_v2_airframe.csv"), index=False)
su = []
for (rule, meth, B), a in AFm.groupby(["rule", "method", "budget"]):
    rr = D[(D.rule == rule) & (D.method == meth) & (D.budget == B)]
    su.append(dict(rule=rule, method=meth, budget=B, recall_mean=a.recall.mean(), recall_min=a.recall.min(),
                   recall_max=a.recall.max(), within_runs=int(rr.within_budget.sum()),
                   events_per_h_mean=rr.fa_events_per_hour.mean(), detected_runs=int(rr.attack_detected.sum()),
                   delay_s_mean=rr.delay_s.mean(), delay_s_max=rr.delay_s.max(),
                   delay_onset_end_s_mean=rr.delay_onset_end_s.mean(), delay_onset_end_s_max=rr.delay_onset_end_s.max(),
                   tail_s_mean=rr.tail_s.mean(), fa_time_s_per_h_mean=a.fa_time_s_per_h.mean()))
SU = pd.DataFrame(su)
SU.to_csv(os.path.join(OUT_DIR, "fa_budget_v2_summary.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for rule in ("pub10_start", "gap9.6"):
    print(f"\n== deployable, rule {rule} ==")
    print(SU[(SU.rule == rule) & (SU.method == "deployable")].round(3).to_string(index=False))
    print(AFm[(AFm.rule == rule) & (AFm.method == "deployable")][
        ["budget", "airframe", "threshold", "recall", "fa_events_per_hour", "within_runs", "detected_runs",
         "delay_s", "delay_onset_end_s", "tail_s"]].round(3).to_string(index=False))
print("\n== deployable, all rules, budget 2/h ==")
print(SU[(SU.method == "deployable") & (SU.budget == 2.0)].round(3).to_string(index=False))
print(f">> written to {OUT_DIR}")
