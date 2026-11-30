# -*- coding: utf-8 -*-
"""R1.6 -- label rules as implemented, per-flight mask statistics, and a search of the raw
dataset for any attack start/stop record that is independent of the EKF and the simulator.

Outputs (results/cases/poison_w50/revision1/):
  r1_6_spoof_mask_stats.csv     per spoofing flight: excursion runs, envelope, reference mask
  r1_6_dos_mask_stats.csv       per Ping DoS flight: baseline, threshold, active fraction
  r1_6_attack_log_search.csv    every file in the simulated set scanned for attack markers
  r1_6_vehicle_commands.csv     distinct vehicle_command ids per used flight
"""
import os, sys, re, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r1_common import CFG, P, OUT, STEP3  # noqa: E402
sys.path.insert(0, STEP3)
import groundtruth_labels as G  # noqa: E402

THR_LOG = float(np.log1p(CFG.SPOOF_INNOV_THR))


def runs(mask):
    """(start, end_inclusive) of contiguous True runs."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    br = np.flatnonzero(np.diff(idx) > 1)
    st = np.r_[idx[0], idx[br + 1]]
    en = np.r_[idx[br], idx[-1]]
    return list(zip(st, en))


def gps_validity(folder):
    gp = glob.glob(os.path.join(folder, "*vehicle_gps_position_0.csv"))
    if not gp:
        return dict(gps_rows="", gps_rows_zero_latlon="", gps_rows_nan="")
    S = pd.read_csv(gp[0], usecols=lambda c: c in ("timestamp", "lat", "lon", "fix_type"))
    nan = int(S[["lat", "lon"]].isna().any(axis=1).sum())
    S = S.dropna(subset=["lat", "lon"])
    zero = int(((S.lat.abs() / 1e7 <= 1e-6) | (S.lon.abs() / 1e7 <= 1e-6)).sum())
    out = dict(gps_rows=len(S) + nan, gps_rows_zero_latlon=zero, gps_rows_nan=nan)
    if "fix_type" in S:
        out["gps_fix_type_values"] = ";".join(map(str, sorted(S.fix_type.dropna().unique().tolist())))
    return out


tx_base = P._tx_baselines()
srows, drows, crows = [], [], []
for af, cls, paths in P.discover_flights():
    folder = os.path.dirname(paths["innovations"])
    df, _ = P._fuse(paths)
    t = df["timestamp"].values.astype("int64"); ts = (t - t[0]) / 1e6
    # vehicle_command ids (any topic that could carry an attack command)
    vc = glob.glob(os.path.join(folder, "*vehicle_command_0.csv"))
    if vc:
        V = pd.read_csv(vc[0], usecols=lambda c: c in ("timestamp", "command"))
        crows.append(dict(airframe=af, attack=cls, n_commands=len(V),
                          distinct_command_ids=";".join(map(str, sorted(V.command.unique().tolist())))))
    else:
        crows.append(dict(airframe=af, attack=cls, n_commands=0, distinct_command_ids="(no topic)"))
    if cls == "GPS Spoofing":
        a = df[["vel_pos_innov[3]", "vel_pos_innov[4]"]].abs().max(axis=1).values
        raw = a > THR_LOG
        rr = runs(raw)
        env = P._active_mask(df, cls, af, tx_base)
        er = runs(env)
        E = G._gt_error(folder)
        rec = dict(airframe=af, innov_samples=len(df),
                   innov_dt_median_s=round(float(np.median(np.diff(t)) / 1e6), 4),
                   innov_dt_max_s=round(float(np.max(np.diff(t)) / 1e6), 3),
                   n_raw_excursion_runs=len(rr),
                   raw_run_lengths_samples=";".join(str(e - s + 1) for s, e in rr),
                   raw_run_starts_s=";".join(f"{ts[s]:.1f}" for s, e in rr),
                   raw_run_ends_s=";".join(f"{ts[e]:.1f}" for s, e in rr),
                   raw_active_samples=int(raw.sum()),
                   envelope_start_s=round(ts[er[0][0]], 1), envelope_end_s=round(ts[er[0][1]], 1),
                   envelope_samples=int(env.sum()), envelope_runs=len(er),
                   **gps_validity(folder))
        if E is not None:
            base = pd.DataFrame({"timestamp": t})
            M = pd.merge_asof(base, E.sort_values("timestamp"), on="timestamp", direction="nearest")
            # how far the nearest GPS sample is from each innovation sample
            Et = E.timestamp.values
            j = np.clip(np.searchsorted(Et, t), 1, len(Et) - 1)
            gap = np.minimum(np.abs(t - Et[j - 1]), np.abs(Et[j] - t)) / 1e6
            ref = (M.err_m > G.GT_THR_M).values
            rf = runs(ref)
            rec.update(sim_reference="yes", ref_gps_rows_used=len(E),
                       ref_err_max_m=round(float(E.err_m.max()), 1),
                       ref_err_median_outside_m=round(float(np.median(M.err_m.values[~ref])), 2),
                       ref_runs=len(rf), ref_start_s=round(ts[rf[0][0]], 1),
                       ref_end_s=round(ts[rf[-1][1]], 1), ref_samples=int(ref.sum()),
                       nearest_gps_gap_median_s=round(float(np.median(gap)), 3),
                       nearest_gps_gap_max_s=round(float(gap.max()), 3),
                       env_vs_ref_onset_diff_s=round(ts[er[0][0]] - ts[rf[0][0]], 2),
                       env_vs_ref_end_diff_s=round(ts[er[0][1]] - ts[rf[-1][1]], 2))
        else:
            gt = glob.glob(os.path.join(folder, "*vehicle_global_position_groundtruth*.csv"))
            gp = glob.glob(os.path.join(folder, "*vehicle_gps_position_0.csv"))
            rec.update(sim_reference=("no: groundtruth present but vehicle_gps_position topic missing"
                                      if gt and not gp else
                                      "no: vehicle_global_position_groundtruth topic missing (HITL)"
                                      if not gt else "no: <50 valid rows"))
        srows.append(rec)
    elif cls == "Ping DoS":
        act = P._active_mask(df, cls, af, tx_base)
        tel = P._read(paths["telemetry_status"], ["rate_tx"])
        tt = tel.timestamp.values
        drows.append(dict(airframe=af, normal_flight_median_rate_tx=round(tx_base.get(af, np.nan), 3),
                          threshold_rate_tx=round(CFG.DOS_TX_MULT * tx_base.get(af, 15.0), 3),
                          telemetry_rows=len(tel),
                          telemetry_dt_median_s=round(float(np.median(np.diff(tt)) / 1e6), 3),
                          rate_tx_median_this_flight=round(float(np.nanmedian(tel.rate_tx)), 3),
                          innov_samples=len(df), active_samples=int(act.sum()),
                          active_frac=round(float(act.mean()), 4),
                          n_active_runs=len(runs(act)),
                          first_active_s=(round(ts[np.argmax(act)], 1) if act.any() else ""),
                          innov_rows_before_first_telemetry=int((t < tt[0]).sum())))

pd.DataFrame(srows).to_csv(os.path.join(OUT, "r1_6_spoof_mask_stats.csv"), index=False)
pd.DataFrame(drows).to_csv(os.path.join(OUT, "r1_6_dos_mask_stats.csv"), index=False)
pd.DataFrame(crows).to_csv(os.path.join(OUT, "r1_6_vehicle_commands.csv"), index=False)

# ------------------------------------------------------------------ attack-log search
KW = re.compile(rb"(spoof|attack|jamm|inject|fake|flood|hping|\bdos\b|ping)", re.I)
KW_TXT = re.compile(r"(spoof|attack|jamm|inject|fake|flood|hping|\bdos\b|ping|glitch)", re.I)
PRINT = re.compile(rb"[\x20-\x7e]{5,}")
lrows = []
for root, _, files in os.walk(CFG.DATA_DIR):
    for fn in files:
        p = os.path.join(root, fn)
        rel = os.path.relpath(p, CFG.DATA_DIR)
        ext = os.path.splitext(fn)[1].lower()
        name_hit = ";".join(sorted(set(m.lower() for m in KW_TXT.findall(fn))))
        hits = ""
        if ext == ".csv":
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                head = f.readline()
            hits = ";".join(sorted(set(c for c in head.strip().split(",") if KW_TXT.search(c))))
            kind = "csv header"
        elif ext in (".ulg", ".tlog", ".plan", ".bin", ".txt", ".json", ".md", ".log"):
            data = open(p, "rb").read()
            found = set()
            for m in PRINT.finditer(data):
                s = m.group()
                if KW.search(s):
                    found.add(s.decode("ascii", "ignore")[:80])
            hits = " | ".join(sorted(found)[:15]) + (f" (+{len(found) - 15} more)" if len(found) > 15 else "")
            kind = "binary/text printable strings"
        else:
            kind = "not scanned (" + ext + ")"
        lrows.append(dict(file=rel, ext=ext, scanned_as=kind, filename_keyword=name_hit, content_hits=hits))
L = pd.DataFrame(lrows)
L.to_csv(os.path.join(OUT, "r1_6_attack_log_search.csv"), index=False, encoding="utf-8")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); pd.set_option("display.max_colwidth", 120)
print(pd.DataFrame(srows).T.to_string())
print(pd.DataFrame(drows).T.to_string())
print(pd.DataFrame(crows).to_string())
print("files scanned:", len(L), L.ext.value_counts().to_dict())
h = L[(L.content_hits != "") | (L.filename_keyword != "")]
print(h[["file", "filename_keyword", "content_hits"]].to_string())
