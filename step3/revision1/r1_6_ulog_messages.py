# -*- coding: utf-8 -*-
"""R1.6 -- decode the logged text messages and in-flight parameter changes of every .ulg file
in the simulated set (minimal ULog reader; no external package). Purpose: look for any
attack start/stop record that does not come from the EKF or the simulator ground truth.

Output: results/cases/poison_w50/revision1/r1_6_ulog_messages.csv
"""
import os, sys, struct
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r1_common import CFG, OUT  # noqa: E402

FMT = {"float": "<f", "int32_t": "<i"}


def read_ulog(path):
    data = open(path, "rb").read()
    assert data[:7] == b"ULog\x01\x12\x35", "not a ULog file"
    t0 = struct.unpack("<Q", data[8:16])[0]
    pos, out, in_data = 16, [], False
    while pos + 3 <= len(data):
        size, typ = struct.unpack("<HB", data[pos:pos + 3])
        body = data[pos + 3:pos + 3 + size]
        pos += 3 + size
        if len(body) < size:
            break
        t = chr(typ)
        if t == "A":
            in_data = True
        if t == "L" and len(body) >= 9:
            lvl = body[0]; ts = struct.unpack("<Q", body[1:9])[0]
            out.append(("logged_message", ts, (ts - t0) / 1e6, int(lvl) - 48 if lvl >= 48 else int(lvl),
                        body[9:].decode("utf-8", "replace")))
        elif t == "C" and len(body) >= 11:
            lvl = body[0]; ts = struct.unpack("<Q", body[3:11])[0]
            out.append(("tagged_message", ts, (ts - t0) / 1e6, int(lvl), body[11:].decode("utf-8", "replace")))
        elif t == "P" and in_data and len(body) > 1:
            kl = body[0]; key = body[1:1 + kl].decode("ascii", "replace")
            ty, name = key.split(" ", 1) if " " in key else ("?", key)
            raw = body[1 + kl:]
            val = struct.unpack(FMT[ty], raw[:4])[0] if ty in FMT and len(raw) >= 4 else raw.hex()
            out.append(("param_change_in_flight", "", "", "", f"{name} = {val}"))
    return out


rows = []
for root, _, files in os.walk(CFG.SIM_DIR):
    for fn in files:
        if fn.lower().endswith(".ulg"):
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, CFG.SIM_DIR)
            try:
                for kind, ts, trel, lvl, msg in read_ulog(p):
                    rows.append(dict(file=rel, kind=kind, timestamp_us=ts, t_from_log_start_s=trel,
                                     level=lvl, text=msg))
            except Exception as e:
                rows.append(dict(file=rel, kind="error", text=repr(e)))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, "r1_6_ulog_messages.csv"), index=False, encoding="utf-8")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110); pd.set_option("display.max_rows", 400)
print(D.groupby(["file", "kind"]).size().to_string())
print(D[["file", "kind", "t_from_log_start_s", "text"]].to_string())
