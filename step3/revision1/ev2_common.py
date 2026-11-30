# -*- coding: utf-8 -*-
# =====================================================================
#  Revision 1 (IJIES 20268083) — shared event machinery for
#  fa_event_eval_v2.py and fa_budget_eval_v2.py.  Copy-and-extend of the
#  logic in step3/fa_event_eval.py and step3/fa_budget_eval.py; the
#  originals are not modified.
#
#  Facts carried over from the originals (verified by the reproduction
#  asserts in the two v2 scripts):
#    * window time stamp       = timestamp of the FIRST sample (ts[st])
#    * merge                   = consecutive alarm windows of one flight are
#                                compared (CHAINING: A-B <= gap and B-C <= gap
#                                => one event even if A-C > gap)
#    * true event              = event with >= 1 window labelled GPS Spoofing
#
#  Additions:
#    * prediction-available time = timestamp of the LAST sample (ts[st+W-1])
#    * attack interval           = [first, last] sample of the corrected
#                                  (envelope) spoofing mask of the flight
#    * alarm interval of event   = [TE(first window), TE(last window) + HOLD],
#                                  HOLD = one stride (0.4 s): a prediction
#                                  stands until the next one is available
# =====================================================================
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
STEP3 = os.path.dirname(HERE)
sys.path.insert(0, STEP3); sys.path.insert(0, os.path.join(STEP3, "experiments"))
import config as CFG
CFG.LABEL_MODE = "window"; CFG.EXCLUDE_LABEL_FEATURES = True; CFG.NORMAL_RATIO = None
import poison_core as P

SP = CFG.CLASSES.index("GPS Spoofing")
SAMPLE_S = 0.2
SEC_PER_WINDOW = SAMPLE_S * CFG.STRIDE           # 0.4 s, also the denominator unit (as published)
HOLD = SEC_PER_WINDOW
OUT_DIR = os.path.join(CFG.RESULTS_DIR, "revision1")
os.makedirs(OUT_DIR, exist_ok=True)
AF_SHORT = {"PX4-H480-SITL": "H480", "PX4-QUAD-HITL": "Q-HITL",
            "PX4-QUAD-SITL": "Q-SITL", "PX4-VTOL-SITL": "VTOL"}

#  largest start-index offset at which two stride-2 windows of 50 samples
#  still share a raw sample: offsets are multiples of STRIDE and must be
#  <= WINDOW-1 = 49  ->  48 samples  ->  48 x 0.2 s = 9.6 s
SHARE_MAX_OFFSET = ((CFG.WINDOW - 1) // CFG.STRIDE) * CFG.STRIDE
SHARE_GAP_S = SHARE_MAX_OFFSET * SAMPLE_S
assert CFG.WINDOW == 50 and CFG.STRIDE == 2 and SHARE_MAX_OFFSET == 48 and abs(SHARE_GAP_S - 9.6) < 1e-9

#  rule name -> (key, gap). key: 'start' / 'end' = time stamp compared;
#  'adjacent' = consecutive rows of the evaluated stream (bridges windows the
#  dataset drops as label-ambiguous); 'share' = start-index offset <= 49 samples.
RULES = {
    "pub10_start": ("start", 10.0),     # the published rule (reproduction)
    "b2b_0.4":     ("end", 0.4),
    "b2b_0.6":     ("end", 0.6),
    "adjacent":    ("adjacent", None),
    "share_idx":   ("share", None),
    "gap9.6":      ("end", SHARE_GAP_S),
    "gap10":       ("end", 10.0),
    "gap30":       ("end", 30.0),
}
EPS = 1e-6


def build_index():
    """Replay of poison_core.build_dataset's windowing (as fa_event_eval.py),
    keeping start/end times, start sample index and the attack interval."""
    tx_base = P._tx_baselines()
    rows, attack, flight_h = [], {}, {}
    for af, cls, paths in P.discover_flights():
        df, _ = P._fuse(paths)
        active = P._active_mask(df, cls, af, tx_base)
        n = len(df)
        if n < CFG.WINDOW:
            continue
        ts = df["timestamp"].values.astype("float64") / 1e6
        fl = f"{af}|{cls}"
        flight_h[fl] = (ts[-1] - ts[0]) / 3600.0
        cls_id = CFG.CLASSES.index(cls)
        if cls == "GPS Spoofing":
            i = np.flatnonzero(active)
            runs = 1 + int(np.sum(np.diff(i) > 1))
            attack[fl] = (ts[i[0]], ts[i[-1]], runs)
        for st in range(0, n - CFG.WINDOW + 1, CFG.STRIDE):
            frac = active[st:st + CFG.WINDOW].mean()
            lab = cls_id if frac >= CFG.ACTIVE_FRAC else 0
            if 0 < frac < CFG.ACTIVE_FRAC and cls_id != 0:
                continue
            rows.append((af, fl, st, ts[st], ts[st + CFG.WINDOW - 1], lab))
    W = pd.DataFrame(rows, columns=["af", "flight", "st", "ts", "te", "y"])
    ov = np.zeros(len(W), bool)
    for fl, (a0, a1, _) in attack.items():
        m = (W.flight.values == fl)
        ov[m] = (W.te.values[m] >= a0) & (W.ts.values[m] <= a1)
    W["overlap"] = ov
    return W, attack, flight_h


class Stream:
    def __init__(self, W, y):
        self.FL = W.flight.values; self.TS = W.ts.values; self.TE = W.te.values
        self.ST = W.st.values; self.OV = W.overlap.values; self.y = y

    def split_flags(self, a, rule):
        """a: sorted dataset indices of alarm windows. Returns bool 'new event starts here'."""
        key, gap = RULES[rule]
        new = np.ones(a.size, bool)
        if a.size < 2:
            return new
        diff_fl = self.FL[a[1:]] != self.FL[a[:-1]]
        if key == "start":
            brk = self.TS[a[1:]] - self.TS[a[:-1]] > gap          # identical to the originals
        elif key == "end":
            brk = self.TE[a[1:]] - self.TE[a[:-1]] > gap + EPS
        elif key == "adjacent":
            brk = (a[1:] - a[:-1]) > 1
        elif key == "share":
            brk = (self.ST[a[1:]] - self.ST[a[:-1]]) > CFG.WINDOW - 1
        new[1:] = diff_fl | brk
        return new

    def events(self, idx, alarm, rule, truth="overlap"):
        """Per event: dict with indices and derived quantities (numpy arrays)."""
        a = idx[alarm]
        if a.size == 0:
            return dict(a=a, starts=np.array([], int), true=np.array([], bool),
                        s=np.array([]), e=np.array([]), fl=np.array([]))
        new = self.split_flags(a, rule)
        starts = np.flatnonzero(new)
        ends = np.r_[starts[1:], a.size] - 1
        hit = (self.OV[a] if truth == "overlap" else (self.y[a] == SP)).astype(int)
        true = np.maximum.reduceat(hit, starts).astype(bool)
        return dict(a=a, starts=starts, ends=ends, true=true,
                    s=self.TE[a[starts]], e=self.TE[a[ends]] + HOLD, fl=self.FL[a[starts]])


def _len_inter(s, e, lo, hi):
    return np.clip(np.minimum(e, hi) - np.maximum(s, lo), 0, None)


def event_metrics(S, ev, idx, attack, hours):
    """Duration / delay metrics for one test airframe (exactly one spoofing flight)."""
    sp_fl = [fl for fl in attack if fl.startswith(S.FL[idx[0]].split("|")[0] + "|")]
    assert len(sp_fl) == 1
    fl0 = sp_fl[0]; on, off, runs = attack[fl0]
    a, s, e, true, efl = ev["a"], ev["s"], ev["e"], ev["true"], ev["fl"]
    m_sp = efl == fl0 if a.size else np.array([], bool)
    #  attack-flight windows of the test set (for perfect-detector reference)
    te_sp = idx[(S.FL[idx] == fl0) & S.OV[idx]]
    first_sp, last_sp = te_sp.min(), te_sp.max()
    r = dict(attack_intervals=runs, attack_onset=on, attack_offset=off, attack_dur_s=off - on,
             first_sp_end_minus_onset_s=S.TE[first_sp] - on,
             perfect_tail_s=S.TE[last_sp] + HOLD - off)
    tl = true & m_sp if a.size else np.array([], bool)
    r["n_events"] = int(a.size and len(s))
    r["n_true_events"] = int(tl.sum())
    r["n_false_events"] = int((~true).sum()) if a.size else 0
    r["false_events_per_h"] = r["n_false_events"] / hours
    r["detected"] = int(r["n_true_events"] > 0)
    #  delays
    al_ov = a[S.OV[a]] if a.size else a
    if al_ov.size:
        k = al_ov.min()
        r["delay_onset_end_s"] = S.TE[k] - on                    # end of first alarm window overlapping attack - onset
        r["delay_firstsp_end_s"] = S.TE[k] - S.TE[first_sp]      # vs first window labelled spoofing (end times)
        r["delay_firstsp_start_s"] = S.TS[k] - S.TS[first_sp]    # paper's definition (start times)
    else:
        r["delay_onset_end_s"] = r["delay_firstsp_end_s"] = r["delay_firstsp_start_s"] = np.nan
    #  durations of true event(s)
    if tl.any():
        r["true_alarm_in_attack_s"] = float(_len_inter(s[tl], e[tl], on, off).sum())
        r["pre_attack_s"] = float(_len_inter(s[tl], e[tl], -np.inf, on).sum())
        r["tail_s"] = float(_len_inter(s[tl], e[tl], off, np.inf).sum())
        r["tail_excess_s"] = float(_len_inter(s[tl], e[tl], S.TE[last_sp] + HOLD, np.inf).sum())
        r["true_event_start_minus_onset_s"] = float(s[tl].min() - on)
    else:
        for c in ("true_alarm_in_attack_s", "pre_attack_s", "tail_s", "tail_excess_s",
                  "true_event_start_minus_onset_s"):
            r[c] = np.nan if c == "true_event_start_minus_onset_s" else 0.0
    #  alarm time outside the attack interval, per flight hour (tails count as false time)
    out_t = 0.0; fe_t = 0.0
    for i in range(len(s)):
        d = e[i] - s[i]
        if efl[i] == fl0:
            d -= _len_inter(s[i], e[i], on, off)
        out_t += d
        if not true[i]:
            fe_t += e[i] - s[i]
    r["fa_time_s_per_h"] = out_t / hours
    r["false_event_time_s_per_h"] = fe_t / hours
    r["mean_false_event_s"] = (fe_t / r["n_false_events"]) if r["n_false_events"] else 0.0
    return r
