# -*- coding: utf-8 -*-
"""R2.5 -- does UAVIDS-2025 carry any capture / session / run identifier?

Read-only check of the raw CSV.  No model is trained.
Outputs (step3/results/cases/poison_w50/revision1/):
  r25_uavids_identifiers.csv   one row per candidate identifier column
  r25_uavids_label_blocks.csv  contiguous label blocks in file (= FlowID) order
  r25_uavids_identifiers.json  summary
"""
import os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))                    # UAV_Detection
FW = os.path.join(ROOT, "framework")
sys.path.insert(0, FW)
from common import paths as P            # noqa: E402
from common import sealing as S          # noqa: E402

OUT = os.path.join(ROOT, "step3", "results", "cases", "poison_w50", "revision1")
os.makedirs(OUT, exist_ok=True)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

df = pd.read_csv(P.UAVIDS_CSV, low_memory=False)
lab = df["label"].astype(str).str.strip()
print("UAVIDS rows", len(df), "columns", list(df.columns))

rows = []
for c in ["FlowID", "SrcAddr", "DstAddr", "SrcPort", "DstPort", "Protocol", "FlowDuration/s"]:
    s = df[c]
    per = {l: int(s[lab == l].nunique()) for l in sorted(lab.unique())}
    rows.append(dict(column=c, n_unique=int(s.nunique()), dtype=str(s.dtype),
                     unique_per_label=json.dumps(per), example=str(s.iloc[0])))
src_net = df["SrcAddr"].astype(str).str.rsplit(".", n=1).str[0]
rows.append(dict(column="SrcAddr /24 subnet", n_unique=int(src_net.nunique()), dtype="derived",
                 unique_per_label=json.dumps(pd.crosstab(src_net, lab).to_dict()), example=src_net.iloc[0]))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "r25_uavids_identifiers.csv"), index=False)

# contiguous label blocks in file order (the file is sorted by FlowID)
assert (np.diff(df["FlowID"].to_numpy()) > 0).all()
y = lab.to_numpy()
ch = np.r_[0, np.where(y[1:] != y[:-1])[0] + 1]
runs = pd.DataFrame(dict(start_row=ch, label=y[ch]))
runs["length"] = np.diff(np.r_[ch, len(y)])
runs["first_flowid"] = df["FlowID"].to_numpy()[ch]
# merge runs into coarse blocks: a run of >= 500 rows of one label is its own block;
# shorter runs are absorbed into the surrounding "mixed" block
blocks, cur = [], None
for r in runs.itertuples():
    big = r.length >= 500
    kind = r.label if big else "mixed"
    if cur is not None and (cur["kind"] == kind == "mixed"):
        cur["end_row"] = r.start_row + r.length
        cur["labels"][r.label] = cur["labels"].get(r.label, 0) + r.length
        continue
    if cur is not None:
        blocks.append(cur)
    cur = dict(kind=kind, start_row=int(r.start_row), end_row=int(r.start_row + r.length),
               labels={r.label: int(r.length)})
blocks.append(cur)
# a "mixed" block that contains a big run neighbour is kept as is; summarise
bt = pd.DataFrame([dict(block=i, kind=b["kind"], start_row=b["start_row"], end_row=b["end_row"],
                        n_rows=b["end_row"] - b["start_row"], labels=json.dumps(b["labels"]))
                   for i, b in enumerate(blocks)])
bt.to_csv(os.path.join(OUT, "r25_uavids_label_blocks.csv"), index=False)
print(bt.to_string())

normal_rows = np.where(y == "Normal Traffic")[0]
summ = dict(
    n_rows=int(len(df)), n_label_runs=int(len(runs)),
    flowid_is_global_row_counter=bool(df["FlowID"].nunique() == len(df) and df["FlowID"].min() == 1),
    normal_traffic_row_span=[int(normal_rows.min()), int(normal_rows.max())],
    normal_traffic_share_of_span=float(len(normal_rows) / (normal_rows.max() - normal_rows.min() + 1)),
    sybil_runs_ge_500=int(((runs.label == "Sybil Attack") & (runs.length >= 500)).sum()),
    dropped_duplicates_in_manifest=int(len(S.uavids_dropped_rows())),
    verdict=("No explicit capture/session/run identifier. FlowID is a global row counter (1..N); addresses are "
             "node IPs reused across labels; ports/protocol are near-constant. File order shows a few long "
             "single-label blocks, but all Normal Traffic sits in ONE contiguous region interleaved with "
             "Blackhole flows, so no inferred block split can place Normal captures on both sides."),
)
with open(os.path.join(OUT, "r25_uavids_identifiers.json"), "w", encoding="utf-8") as f:
    json.dump(summ, f, indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1))
