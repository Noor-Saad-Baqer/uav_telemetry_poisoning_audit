# -*- coding: utf-8 -*-
"""R1.1 -- flight manifest, per-fold accounting, prevalence (all flights vs evaluated folds).

Outputs (step3/results/cases/poison_w50/revision1/):
  r1_1_flight_manifest.csv   one row per flight folder (18 folders; 16 used)
  r1_1_fold_accounting.csv   one row per LOAO fold + pooled rows
  r1_1_window_manifest.csv   one row per window position (incl. dropped transition windows)
  r1_1_summary.json          prevalence numbers and reproduction checks
"""
import os, sys, json, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r1_common import CFG, P, OUT, SP, NC, load_reference_sets, STEP3  # noqa: E402
sys.path.insert(0, STEP3)
import groundtruth_labels as G  # noqa: E402  (main() is guarded; only _gt_error is used)

CL = CFG.CLASSES
R = load_reference_sets()
kept, meta_all, sel = R["kept"], R["meta_all"], R["sel"]

# ------------------------------------------------------------------ flights
used = {f"{af}|{cls}": paths for af, cls, paths in P.discover_flights()}
rows = []
for af in sorted(os.listdir(CFG.SIM_DIR)):
    afp = os.path.join(CFG.SIM_DIR, af)
    if not os.path.isdir(afp):
        continue
    for cls in CL:
        folder = os.path.join(afp, cls)
        if not os.path.isdir(folder):
            continue
        key = f"{af}|{cls}"
        innov = P._topic(folder, "innovations")
        telem = P._topic(folder, "telemetry_status")
        gt = glob.glob(os.path.join(folder, "*vehicle_global_position_groundtruth*.csv"))
        gps = glob.glob(os.path.join(folder, "*vehicle_gps_position_0.csv"))
        r = dict(flight_folder=f"Simulated - OTU Survey/{af}/{cls}", airframe=af,
                 platform="HITL" if af.endswith("HITL") else "SITL", attack=cls,
                 log_id=(os.path.basename(innov or telem or "").split("_ekf2")[0]
                         .split("_telemetry")[0] or ""),
                 has_innovations=bool(innov), has_telemetry_status=bool(telem),
                 has_gps_position=bool(gps), has_global_position_groundtruth=bool(gt))
        if key not in used:
            r.update(used_in_study=False,
                     reason_excluded=("no ekf2_innovations topic" if not innov else
                                      "no telemetry_status topic"),
                     label_source="n/a (flight not used)", role="not used")
            rows.append(r); continue
        E = G._gt_error(folder)
        simref = E is not None
        if cls == "Normal":
            src = "none needed: every window labelled Normal (active mask all-False)"
        elif cls == "GPS Spoofing":
            src = ("innovation envelope; simulator reference available (validation only)" if simref
                   else "innovation envelope only; no simulator reference")
        else:
            src = "transmission-rate mask: rate_tx > 1.5 x median rate_tx of same airframe's Normal flight"
        m = meta_all[meta_all.flight == key]
        k = kept[kept.flight == key]
        b = k[k.in_balanced]
        ps = R["persig"][key]
        act = ps["active"]; t = ps["df"]["timestamp"].values
        dt = np.diff(t) / 1e6
        r.update(used_in_study=True, reason_excluded="",
                 label_source=src, simulator_reference_available=simref,
                 role=("test fold " + af if af in CFG.TEST_AIRFRAMES else "training-only (never held out)"),
                 raw_samples=len(t), median_dt_s=round(float(np.median(dt)), 4),
                 duration_s=round((t[-1] - t[0]) / 1e6, 1),
                 active_samples=int(act.sum()),
                 active_first_s=(round((t[np.argmax(act)] - t[0]) / 1e6, 1) if act.any() else ""),
                 active_last_s=(round((t[len(act) - 1 - np.argmax(act[::-1])] - t[0]) / 1e6, 1)
                                if act.any() else ""),
                 window_positions=len(m),
                 dropped_transition=int((m.status == "dropped_transition").sum()),
                 **{f"native_{c}": int((k.label == i).sum()) for i, c in enumerate(CL)},
                 native_total=len(k),
                 **{f"rebalanced_{c}": int((b.label == i).sum()) for i, c in enumerate(CL)},
                 rebalanced_total=len(b))
        rows.append(r)
man = pd.DataFrame(rows)
man.to_csv(os.path.join(OUT, "r1_1_flight_manifest.csv"), index=False, encoding="utf-8")

# ------------------------------------------------------------------ folds
y = kept.label.values; g = kept.airframe.values; inb = kept.in_balanced.values


def cnt(mask):
    return [int(((y == i) & mask).sum()) for i in range(NC)]


frows = []
for af in CFG.TEST_AIRFRAMES:
    te = g == af; tr = ~te
    rec = dict(fold=af)
    for tag, base in [("native", np.ones(len(y), bool)), ("rebalanced", inb)]:
        ctr, cte = cnt(tr & base), cnt(te & base)
        for i, c in enumerate(CL):
            rec[f"{tag}_train_{c}"] = ctr[i]
        rec[f"{tag}_train_total"] = sum(ctr)
        for i, c in enumerate(CL):
            rec[f"{tag}_test_{c}"] = cte[i]
        rec[f"{tag}_test_total"] = sum(cte)
        rec[f"{tag}_test_prevalence"] = round(cte[SP] / sum(cte), 5)
        rec[f"{tag}_train_prevalence"] = round(ctr[SP] / sum(ctr), 5)
    frows.append(rec)
fd = pd.DataFrame(frows)
num = [c for c in fd.columns if c != "fold" and "prevalence" not in c]
pooled = {"fold": "POOLED 4 test folds (test columns only meaningful)"}
for c in num:
    pooled[c] = int(fd[c].sum()) if "_test_" in c else ""
for tag in ("native", "rebalanced"):
    pooled[f"{tag}_test_prevalence"] = round(pooled[f"{tag}_test_GPS Spoofing"] / pooled[f"{tag}_test_total"], 5)
allrow = {"fold": "ALL 16 flights (whole dataset)"}
for tag, base in [("native", np.ones(len(y), bool)), ("rebalanced", inb)]:
    c_all = cnt(base)
    for i, c in enumerate(CL):
        allrow[f"{tag}_test_{c}"] = c_all[i]
    allrow[f"{tag}_test_total"] = sum(c_all)
    allrow[f"{tag}_test_prevalence"] = round(c_all[SP] / sum(c_all), 5)
tro = {"fold": "TRAINING-ONLY airframes (PLANE-SITL + TAIL-SITL)"}
to = np.isin(g, CFG.TRAIN_ONLY_AIRFRAMES)
for tag, base in [("native", np.ones(len(y), bool)), ("rebalanced", inb)]:
    c_to = cnt(to & base)
    for i, c in enumerate(CL):
        tro[f"{tag}_test_{c}"] = c_to[i]
    tro[f"{tag}_test_total"] = sum(c_to)
fd = pd.concat([fd, pd.DataFrame([pooled, tro, allrow])], ignore_index=True)
fd.to_csv(os.path.join(OUT, "r1_1_fold_accounting.csv"), index=False, encoding="utf-8")

# ------------------------------------------------------------------ windows
wm = meta_all.copy()
wm["t_start_s"] = ((wm.t0_us - wm.flight_t0_us) / 1e6).round(2)
wm["t_end_s"] = ((wm.t1_us - wm.flight_t0_us) / 1e6).round(2)
wm = wm.merge(kept[["flight", "pos", "in_balanced"]], on=["flight", "pos"], how="left")
wm["in_balanced"] = wm["in_balanced"].fillna(False).astype(bool)
wm["label_name"] = np.where(wm.status == "kept", wm.label.map(dict(enumerate(CL))), "")
wm.drop(columns=["t0_us", "t1_us", "flight_t0_us"]).to_csv(
    os.path.join(OUT, "r1_1_window_manifest.csv"), index=False, encoding="utf-8")

# ------------------------------------------------------------------ summary
te4 = np.isin(g, CFG.TEST_AIRFRAMES)
summ = dict(
    reproduction=R["checks"], balancing_cap=R["cap"],
    balancing_info={CL[c]: v for c, v in R["info"].items()},
    native_total=int(len(y)), native_spoof=int((y == SP).sum()),
    prevalence_all16=round(float((y == SP).mean()), 6),
    pooled4_native_spoof=int(((y == SP) & te4).sum()), pooled4_native_total=int(te4.sum()),
    prevalence_pooled4=round(float(((y == SP) & te4).sum() / te4.sum()), 6),
    rebalanced_spoof_tested=int(((y == SP) & te4 & inb).sum()),
    rebalanced_spoof_training_only=int(((y == SP) & ~te4 & inb).sum()),
    rebalanced_prevalence_all=round(float((y[inb] == SP).mean()), 6),
    rebalanced_prevalence_pooled4=round(float(((y == SP) & te4 & inb).sum() / (te4 & inb).sum()), 6),
)
with open(os.path.join(OUT, "r1_1_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summ, f, indent=2, ensure_ascii=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(man[["airframe", "attack", "used_in_study", "role", "simulator_reference_available",
           "raw_samples", "window_positions", "dropped_transition",
           "native_Normal", "native_GPS Spoofing", "native_Ping DoS",
           "rebalanced_Normal", "rebalanced_GPS Spoofing", "rebalanced_Ping DoS"]].to_string())
print(fd.T.to_string())
print(json.dumps(summ, indent=1, ensure_ascii=False))
