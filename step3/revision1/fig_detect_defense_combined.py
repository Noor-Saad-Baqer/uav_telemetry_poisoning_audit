# -*- coding: utf-8 -*-
"""Page-saving revision: the paper's detection heatmap and defense-outcome bars as ONE figure, drawn at its
printed size (6.6 in wide) so the text stays legible. Data: p3_detection.csv (ROC-AUC, mean over the 36 runs at
10-30%) and p3_defense.csv (seed mean per airframe, then mean +- SD across the four airframes), as in the
submitted Figs. 4-5. Out: results/cases/poison_w50/revision1/fig_detect_defense_combined.png (300 dpi)
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config as CFG

RES = CFG.RESULTS_DIR
OUT = os.path.join(RES, "revision1")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False})

det = pd.read_csv(os.path.join(RES, "p3_detection.csv"))
det = det[det.rate.isin([0.1, 0.2, 0.3])]
ATT = [("random_flip", "Random flip"), ("targeted_flip", "Targeted flip"), ("backdoor", "Backdoor"),
       ("clean_label", "Clean-label")]
DET = [("loss_based", "Loss"), ("loss_deviation", "Loss dev."), ("knn_consistency", "k-NN"),
       ("activation_cluster", "Act. clust."), ("spectral", "Spectral")]
M = np.array([[det[(det.attack == a) & (det.detector == k)].auc.mean() for k, _ in DET] for a, _ in ATT])

dfn = pd.read_csv(os.path.join(RES, "p3_defense.csv"))
DEFS = [("none", "No defense", "#8c8c84"), ("filtered_retrain", "Filtering", "#3b6ea5"),
        ("relabel_retrain", "Relabeling", "#5b4b8a"), ("trimmed_agg", "Trimmed aggregation", "#2e8b6f")]
RATES = [0.1, 0.2, 0.3]


def stat(attack, defense, col):
    s = dfn[(dfn.attack == attack) & (dfn.defense == defense)]
    out = []
    for r in RATES:
        a = s[np.isclose(s.rate, r)].groupby("fold")[col].mean()
        out.append((a.mean(), a.std(ddof=1)))
    return np.array(out)


fig = plt.figure(figsize=(7.0, 2.55))
gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], wspace=0.42, left=0.105, right=0.995, top=0.80,
                      bottom=0.2)
ax = fig.add_subplot(gs[0])
im = ax.imshow(M, cmap="RdBu", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, fontweight="bold",
                color="white" if (v > 0.8 or v < 0.2) else "black")
ax.set_xticks(range(len(DET))); ax.set_xticklabels([n for _, n in DET], rotation=30, ha="right")
ax.set_yticks(range(len(ATT))); ax.set_yticklabels([n for _, n in ATT])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("(a) Poison detection (ROC-AUC)", loc="left")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[0, 0.5, 1])
cb.ax.tick_params(labelsize=7.5)

x = np.arange(len(RATES)); w = 0.2
for pos, (attack, col, title, ylab) in enumerate(
        [("backdoor", "asr", "(b) Backdoor", "Backdoor success rate"),
         ("targeted_flip", "spoof_recall", "(c) Targeted flipping", "GPS Spoofing recall")]):
    a2 = fig.add_subplot(gs[pos + 1])
    for k, (dk, lab, c) in enumerate(DEFS):
        st = stat(attack, dk, col)
        a2.bar(x + (k - 1.5) * w, st[:, 0], w, yerr=st[:, 1], capsize=1.8, color=c, edgecolor="black",
               lw=0.4, error_kw={"elinewidth": 0.7}, label=lab)
    a2.set_xticks(x); a2.set_xticklabels([f"{int(r*100)}%" for r in RATES])
    a2.set_ylim(0, 1.05); a2.set_ylabel(ylab); a2.set_xlabel("Poisoning rate")
    a2.set_title(title, loc="left")
    a2.grid(axis="y", ls="--", alpha=0.3)
    if pos == 0:
        h, l = a2.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.66, 1.0), handlelength=1.2,
           columnspacing=1.0)
fig.savefig(os.path.join(OUT, "fig_detect_defense_combined.png"), dpi=300)
print("saved; heatmap\n", pd.DataFrame(M, index=[n for _, n in ATT], columns=[n for _, n in DET]).round(2))
