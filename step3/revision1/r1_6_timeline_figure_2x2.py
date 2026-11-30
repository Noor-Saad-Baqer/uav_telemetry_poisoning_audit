# -*- coding: utf-8 -*-
"""R1.6 -- labelled timeline, one panel per GPS-spoofing flight (4 evaluated airframes +
PLANE-SITL, which is training-only). Monochrome, Times-like font, no result numbers.

Each panel (time = s from the first ekf2_innovations sample of that flight, zoomed on the attack):
  top    : max(|vel_pos_innov[3]|,|vel_pos_innov[4]|) after the signed log1p used by the
           pipeline, with the threshold log1p(10 m) (dashed)
  strips : (1) standard (raw threshold) mask, (2) corrected envelope mask (= training label
           mask), (3) simulator-reference mask |GPS - ground truth| > 50 m (or 'not available'),
           (4) window labels at window start (filled = GPS Spoofing, hatched = transition
           window excluded, blank = Normal); 50-sample windows, stride 2.
Outputs: results/cases/poison_w50/revision1/r1_6_label_timeline.png (300 dpi) and .pdf
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r1_common import CFG, P, OUT, SP, build_with_meta, STEP3  # noqa: E402
sys.path.insert(0, STEP3)
import groundtruth_labels as G  # noqa: E402

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
                     "mathtext.fontset": "stix", "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

_, meta, _, persig = build_with_meta("window", True, want_X=False, keep_signals=True)
THR = np.log1p(CFG.SPOOF_INNOV_THR)
ORDER = [("PX4-H480-SITL", "test fold"), ("PX4-QUAD-HITL", "test fold"),
         ("PX4-QUAD-SITL", "test fold"), ("PX4-VTOL-SITL", "test fold"),
         ]
paths = {af: p for af, c, p in P.discover_flights() if c == "GPS Spoofing"}


def spans(mask, t, dt):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    br = np.flatnonzero(np.diff(idx) > 1)
    st = np.r_[idx[0], idx[br + 1]]; en = np.r_[idx[br], idx[-1]]
    return [(t[a], t[b] + dt) for a, b in zip(st, en)]


fig = plt.figure(figsize=(7.16, 4.75))
outer = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.06, left=0.125, right=0.99, top=0.955, bottom=0.2)
letters = "abcde"
SHORT = {"test fold": "test fold", "training-only, never tested": "training only"}
for k, (af, role) in enumerate(ORDER):
    col = k % 2
    key = f"{af}|GPS Spoofing"
    df = persig[key]["df"]; env = persig[key]["active"]
    t_us = df["timestamp"].values.astype("int64"); t = (t_us - t_us[0]) / 1e6
    a = df[["vel_pos_innov[3]", "vel_pos_innov[4]"]].abs().max(axis=1).values
    raw = a > THR
    folder = os.path.dirname(paths[af]["innovations"])
    E = G._gt_error(folder)
    ref = None
    if E is not None:
        M = pd.merge_asof(pd.DataFrame({"timestamp": t_us}), E.sort_values("timestamp"),
                          on="timestamp", direction="nearest")
        ref = (M.err_m > G.GT_THR_M).values
    ie = np.flatnonzero(env)
    lo, hi = t[ie[0]] - 22, t[ie[-1]] + 22
    sel = (t >= lo) & (t <= hi)
    dt = 0.2

    inner = outer[k // 2, col].subgridspec(2, 1, height_ratios=[1.45, 1.35], hspace=0.06)
    ax = fig.add_subplot(inner[0]); axm = fig.add_subplot(inner[1], sharex=ax)
    ax.plot(t[sel], a[sel], color="black", lw=0.7)
    ax.axhline(THR, color="black", ls="--", lw=0.8)
    ax.set_xlim(lo, hi)
    ax.set_yticks([0, 10])
    if col == 0:
        ax.set_ylabel("log(1+|innov.|)", labelpad=8)
    ax.tick_params(labelbottom=False, labelleft=(col == 0), direction="in", length=2.5)
    note = "" if ref is not None else ", no reference"
    ax.set_title(f"({letters[k]}) {af.replace('PX4-', '')}: {SHORT[role]}{note}", loc="left", pad=3)

    # ---------------- strips ----------------
    rows = ["Standard mask", "Envelope (label)", "Sim. reference", "Window label"]
    h = 0.62
    for r, _ in enumerate(rows):
        axm.axhline(r, color="0.85", lw=0.4, zorder=0)
    for s0, s1 in spans(raw & sel, t, dt):
        axm.add_patch(Rectangle((s0, 3 - h / 2), s1 - s0, h, fc="0.45", ec="none"))
    for s0, s1 in spans(env & sel, t, dt):
        axm.add_patch(Rectangle((s0, 2 - h / 2), s1 - s0, h, fc="black", ec="none"))
    if ref is not None:
        for s0, s1 in spans(ref & sel, t, dt):
            axm.add_patch(Rectangle((s0, 1 - h / 2), s1 - s0, h, fc="white", ec="black",
                                    hatch="//////", lw=0.6))
    else:
        axm.text((lo + hi) / 2, 1, "not available", ha="center", va="center", fontsize=8.5,
                 style="italic")
    # window labels drawn at the window CENTRE sample (start + W/2), each cell extending to the
    # centre of the next window position, so consecutive windows form one continuous bar
    W = meta[meta.flight == key].sort_values("pos")
    tc = t[W.start.values + CFG.WINDOW // 2]
    tc_next = np.r_[tc[1:], tc[-1] + CFG.STRIDE * dt]
    labs, stts = W.label.values, W.status.values
    for kind, fc, ec, hatch in (("drop", "white", "0.35", "xxxx"), ("spoof", "black", "none", None)):
        m = (stts == "dropped_transition") if kind == "drop" else ((labs == SP) & (stts == "kept"))
        m &= (tc >= lo) & (tc <= hi)
        idx = np.flatnonzero(m)
        if idx.size == 0:
            continue
        br = np.flatnonzero(np.diff(idx) > 1)
        for a0, b0 in zip(np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]]):
            axm.add_patch(Rectangle((tc[a0], -h / 2), tc_next[b0] - tc[a0], h, fc=fc, ec=ec,
                                    hatch=hatch, lw=0.0))
    axm.set_ylim(-0.6, 3.6)
    axm.set_yticks([3, 2, 1, 0]); axm.set_yticklabels(rows if col == 0 else [])
    axm.tick_params(axis="y", length=0, pad=2, labelsize=8)
    axm.tick_params(axis="x", direction="in", length=2.5)
    for s in ("top", "right"):
        axm.spines[s].set_visible(False); ax.spines[s].set_visible(False)
    if k >= len(ORDER) - 2:
        axm.set_xlabel("Time from start of flight log (s)")

handles = [Line2D([], [], color="black", lw=0.8, label="EKF position innovation (log-scaled)"),
           Line2D([], [], color="black", lw=0.8, ls="--", label="Threshold, log(1 + 10 m)"),
           Patch(fc="0.45", ec="none", label="Standard mask (samples above threshold)"),
           Patch(fc="black", ec="none", label="Envelope mask / GPS-Spoofing window"),
           Patch(fc="white", ec="black", hatch="//////", lw=0.6, label="Simulator reference, |GPS - truth| > 50 m"),
           Patch(fc="white", ec="0.35", hatch="xxxx", lw=0.6, label="Transition window, excluded (at window centre)")]
legax = fig.add_axes([0.05, 0.0, 0.9, 0.09]); legax.axis("off")
legax.legend(handles=handles, loc="center", ncol=3, frameon=False, handlelength=2.0, fontsize=7.5, columnspacing=1.2)
for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
    fig.savefig(os.path.join(OUT, f"r1_6_label_timeline_2x2.{ext}"), **kw)
print("saved", os.path.join(OUT, "r1_6_label_timeline.png"))
