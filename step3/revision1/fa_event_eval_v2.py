# -*- coding: utf-8 -*-
# =====================================================================
#  Revision 1 — event-level false alarms under alternative event
#  definitions (reviewer R1.2, R2.4). Copy-and-extend of
#  step3/fa_event_eval.py (unchanged).
#
#  Step A  reproduce the published native-prevalence tuned-threshold numbers
#          with the ORIGINAL rule (start times, gap 10 s, chaining) and stop
#          if anything differs:
#            86.9 FA windows/h [34.9, 144.0]; 2.7 false events/h [0.0, 10.1];
#            52.5 % of FP windows inside the true alarm; post-attack overrun
#            13.6-16.8 s, never pre-attack; H480 11-13 false events; attack
#            raised in 12/12 runs; exposure 0.32-1.18 h.
#  Step B  prediction-available time = window END; rules in ev2_common.RULES;
#          per (rule, airframe, seed): exposure, attack intervals, detected,
#          delays, false events, durations, false-alarm time per hour.
#
#  Run:  python step3/revision1/fa_event_eval_v2.py
#  Out:  step3/results/cases/poison_w50/revision1/fa_events_v2_runs.csv
#        .../fa_events_v2_airframe.csv, fa_events_v2_summary.csv,
#        .../_outer_proba.npz (cache reused by fa_budget_eval_v2.py)
# =====================================================================
import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ev2_common import *          # noqa: F401,F403  (CFG, P, SP, RULES, ...)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

SEEDS = [0, 1, 2]
X, y, g, f, names = P.build_dataset(verbose=False)
W, ATTACK, FLIGHT_H = build_index()
ok = (len(W) == len(y) and (W.y.values == y).all() and (W.af.values == g).all() and (W.flight.values == f).all())
print(f">> replay: {len(W)} windows, matches dataset = {ok}", flush=True)
if not ok:
    sys.exit("!! replay mismatch — stopping")
S = Stream(W, y)
#  'window overlaps the corrected attack interval' must equal 'labelled spoofing'
same = (S.OV == (y == SP))
print(f">> overlap-with-attack == labelled-spoofing for all windows: {same.all()}", flush=True)
if not same.all():
    sys.exit("!! overlap/label mismatch — stopping")

#  ---- verify 9.6 s: end-time gap <= 9.6 s  vs  start-index offset <= 49 samples ----
print(">> 9.6 s check: pairs of windows of one flight, end-time gap <= 9.6 s vs share a raw sample", flush=True)
chk = []
for af in CFG.TEST_AIRFRAMES:
    ii = np.flatnonzero(W.af.values == af)
    n_mis = n_tot = 0; mis_ex = []
    for k in range(1, 40):
        i, j = ii[:-k], ii[k:]
        m = S.FL[i] == S.FL[j]
        i, j = i[m], j[m]
        share = (S.ST[j] - S.ST[i]) <= CFG.WINDOW - 1
        t96 = (S.TE[j] - S.TE[i]) <= SHARE_GAP_S + EPS
        n_tot += i.size; bad = share != t96; n_mis += int(bad.sum())
        if bad.any():
            mis_ex.append((S.ST[j] - S.ST[i])[bad][:3])
    chk.append(dict(fold=af, pairs=n_tot, mismatches=n_mis))
    print(f"   {af:15s} pairs={n_tot:7d}  mismatches={n_mis}", flush=True)


def tune_threshold(proba_tr, y_tr):          # identical to prevalence_eval.py
    pos = (y_tr == SP); best = (-1.0, 0.5)
    for t in np.linspace(0.01, 0.95, 60):
        p = proba_tr > t
        tp = (p & pos).sum(); fp = (p & ~pos).sum(); fn = (~p & pos).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[0]:
            best = (f1, t)
    return best[1]


def events_orig(idx, alarm, gap):            # verbatim logic of fa_event_eval.events
    ev = []; fl = W.flight.values; T = W.ts.values
    cur, last_t, last_fl = None, None, None
    for i in idx[alarm]:
        if cur is not None and fl[i] == last_fl and T[i] - last_t <= gap:
            cur.append(i)
        else:
            if cur is not None:
                ev.append(cur)
            cur = [i]
        last_t, last_fl = T[i], fl[i]
    if cur is not None:
        ev.append(cur)
    return ev


ref = pd.read_csv(os.path.join(CFG.RESULTS_DIR, "p3_fa_events.csv"))
ref = ref[ref.arm == "native_tuned"]
cache = {}
rep, rows = [], []
T = W.ts.values
for af, tr, te in P.loao_folds(g):
    if SP not in set(y[te]):
        continue
    hours = len(te) * SEC_PER_WINDOW / 3600.0
    hours_flight = sum(FLIGHT_H[fl] for fl in set(W.flight.values[te]))
    for seed in SEEDS:
        sc = StandardScaler().fit(X[tr])
        m = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=seed).fit(sc.transform(X[tr]), y[tr])
        Pte = m.predict_proba(sc.transform(X[te]))
        thr = tune_threshold(m.predict_proba(sc.transform(X[tr]))[:, SP], y[tr])
        cache[f"{af}|{seed}"] = Pte[:, SP].astype("float64"); cache[f"{af}|{seed}|thr"] = np.array([thr])
        pred = Pte.argmax(1); pred[Pte[:, SP] > thr] = SP
        alarm = pred == SP; pos = y[te] == SP
        # ---------------- Step A: original rule ----------------
        fp_w = int((alarm & ~pos).sum())
        sp_idx = te[pos]; a0, a1 = T[sp_idx].min(), T[sp_idx].max()
        ev = events_orig(te, alarm, 10.0)
        false_ev = [e for e in ev if not (y[e] == SP).any()]
        true_ev = [e for e in ev if (y[e] == SP).any()]
        e_true = np.array([i for e in true_ev for i in e], dtype=int)
        fp_true = e_true[y[e_true] != SP] if e_true.size else e_true
        rA = dict(fold=af, seed=seed, hours=hours, fp_windows=fp_w, fa_per_hour_window=fp_w / hours,
                  false_events_overlap=len(false_ev), fa_per_hour_overlap=len(false_ev) / hours,
                  attack_detected_overlap=int(len(true_ev) > 0), fp_in_true_events_overlap=int(fp_true.size),
                  overrun_pre_s_overlap=float((T[fp_true] < a0).sum() * SEC_PER_WINDOW),
                  overrun_post_s_overlap=float((T[fp_true] > a1).sum() * SEC_PER_WINDOW))
        r0 = ref[(ref.fold == af) & (ref.seed == seed)].iloc[0]
        for c, v in rA.items():
            if c in ("fold", "seed"):
                continue
            if abs(float(v) - float(r0[c])) > 1e-6:
                sys.exit(f"!! {af} seed {seed}: {c} = {v} vs published {r0[c]} — stopping")
        #  the vectorised rule 'pub10_start' must give the same event count
        evv = S.events(te, alarm, "pub10_start", truth="label")
        assert int((~evv["true"]).sum()) == len(false_ev)
        rep.append(rA)
        # ---------------- Step B: all definitions ----------------
        for rule in RULES:
            evr = S.events(te, alarm, rule, truth="overlap")
            met = event_metrics(S, evr, te, ATTACK, hours)
            rows.append(dict(rule=rule, fold=af, airframe=AF_SHORT[af], seed=seed, threshold=thr,
                             hours=hours, hours_flight=hours_flight, fp_windows=fp_w,
                             fa_windows_per_h=fp_w / hours, **met))
        print(f"   {af:15s} seed={seed} thr={thr:.3f} FPwin={fp_w} pubFE={len(false_ev)}  "
              + " ".join(f"{r['rule']}={r['n_false_events']}" for r in rows[-len(RULES):]), flush=True)

# ---------------- Step A aggregates (published numbers) ----------------
A = pd.DataFrame(rep)
fa = A.groupby("fold")[["fa_per_hour_window", "fa_per_hour_overlap", "hours"]].mean()
share = A.fp_in_true_events_overlap.sum() / A.fp_windows.sum()
h480 = A[A.fold == "PX4-H480-SITL"].false_events_overlap
checks = {
    "86.9 FA windows/h": round(fa.fa_per_hour_window.mean(), 1) == 86.9,
    "[34.9, 144.0]": (round(fa.fa_per_hour_window.min(), 1), round(fa.fa_per_hour_window.max(), 1)) == (34.9, 144.0),
    "2.7 false events/h": round(fa.fa_per_hour_overlap.mean(), 1) == 2.7,
    "[0.0, 10.1]": (round(fa.fa_per_hour_overlap.min(), 1), round(fa.fa_per_hour_overlap.max(), 1)) == (0.0, 10.1),
    "52.5 % in true alarm": round(100 * share, 1) == 52.5,
    "overrun 13.6-16.8 s": (round(A.overrun_post_s_overlap.min(), 1), round(A.overrun_post_s_overlap.max(), 1)) == (13.6, 16.8),
    "never before attack": (A.overrun_pre_s_overlap == 0).all(),
    "H480 11-13 events in 1.18 h": (h480.min(), h480.max()) == (11, 13) and round(A[A.fold == "PX4-H480-SITL"].hours.iloc[0], 2) == 1.18,
    "attack raised 12/12": A.attack_detected_overlap.sum() == 12,
    "exposure 0.32-1.18 h": (round(fa.hours.min(), 2), round(fa.hours.max(), 2)) == (0.32, 1.18),
}
for k, v in checks.items():
    print(f"   reproduce {k:30s} {'OK' if v else 'FAIL'}", flush=True)
if not all(checks.values()):
    sys.exit("!! published numbers not reproduced — stopping")
print(">> Step A: all published event numbers reproduced", flush=True)

np.savez_compressed(os.path.join(OUT_DIR, "_outer_proba.npz"), **cache)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT_DIR, "fa_events_v2_runs.csv"), index=False)
pd.DataFrame(chk).to_csv(os.path.join(OUT_DIR, "fa_events_v2_share_check.csv"), index=False)

COLS = ["hours", "hours_flight", "attack_intervals", "detected", "delay_onset_end_s", "delay_firstsp_end_s",
        "delay_firstsp_start_s", "first_sp_end_minus_onset_s", "n_false_events", "false_events_per_h",
        "true_alarm_in_attack_s", "attack_dur_s", "pre_attack_s", "tail_s", "tail_excess_s", "perfect_tail_s",
        "fa_time_s_per_h", "false_event_time_s_per_h", "fa_windows_per_h"]
AFm = R.groupby(["rule", "fold", "airframe"])[COLS].mean().reset_index()
AFm["detected_runs"] = R.groupby(["rule", "fold"]).detected.sum().values
AFm["false_events_min"] = R.groupby(["rule", "fold"]).n_false_events.min().values
AFm["false_events_max"] = R.groupby(["rule", "fold"]).n_false_events.max().values
AFm["tail_min"] = R.groupby(["rule", "fold"]).tail_s.min().values
AFm["tail_max"] = R.groupby(["rule", "fold"]).tail_s.max().values
AFm.to_csv(os.path.join(OUT_DIR, "fa_events_v2_airframe.csv"), index=False)

summ = []
for rule in RULES:
    a = AFm[AFm.rule == rule]; rr = R[R.rule == rule]
    d = dict(rule=rule)
    for c in ("false_events_per_h", "fa_time_s_per_h", "false_event_time_s_per_h", "tail_s", "delay_onset_end_s",
              "delay_firstsp_start_s", "true_alarm_in_attack_s"):
        d[c + "_mean"] = a[c].mean(); d[c + "_min"] = a[c].min(); d[c + "_max"] = a[c].max()
    d["tail_run_min"] = rr.tail_s.min(); d["tail_run_max"] = rr.tail_s.max()
    d["pre_attack_run_max"] = rr.pre_attack_s.max()
    d["detected_runs"] = int(rr.detected.sum())
    d["h480_share_false_events"] = rr[rr.fold == "PX4-H480-SITL"].n_false_events.sum() / max(1, rr.n_false_events.sum())
    d["h480_false_events_range"] = f"{rr[rr.fold == 'PX4-H480-SITL'].n_false_events.min()}-{rr[rr.fold == 'PX4-H480-SITL'].n_false_events.max()}"
    summ.append(d)
SU = pd.DataFrame(summ)
SU.to_csv(os.path.join(OUT_DIR, "fa_events_v2_summary.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("\n== per airframe (mean over 3 seeds), rule gap9.6 (end times, chaining) ==")
print(AFm[AFm.rule == "gap9.6"][["airframe", "hours", "hours_flight", "attack_intervals", "detected_runs",
      "delay_onset_end_s", "delay_firstsp_start_s", "n_false_events", "false_events_min", "false_events_max",
      "false_events_per_h", "true_alarm_in_attack_s", "tail_s", "tail_min", "tail_max", "tail_excess_s",
      "fa_time_s_per_h", "false_event_time_s_per_h"]].round(2).to_string(index=False))
print("\n== definition sensitivity (mean over airframes [min, max]) ==")
print(SU.round(2).to_string(index=False))
print(f">> written to {OUT_DIR}")
