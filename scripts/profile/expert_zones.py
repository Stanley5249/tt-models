"""Per-zone timing of the expert programs from a device profile log."""

import sys

import pandas as pd

log = sys.argv[1]
names = (
    sys.argv[2].split(",")
    if len(sys.argv) > 2
    else ["ROUTE", "GU", "DN", "HWAIT", "EXCH", "TAIL", "RD"]
)
cols = [
    "PCIe slot",
    " core_x",
    " core_y",
    " RISC processor type",
    " time[cycles since reset]",
    " run host ID",
    " trace id",
    " trace id counter",
    " zone name",
    " type",
]
df = pd.read_csv(log, skiprows=1, usecols=lambda c: c in cols)
df.columns = [c.strip() for c in df.columns]
df = df[df["zone name"].isin(names + ["BRISC-FW"]) & (df["PCIe slot"] == 0)]
z = df[df["zone name"].isin(names)].copy()
z["core"] = list(zip(z.core_x, z.core_y))
key = ["run host ID", "trace id counter", "core", "zone name"]
st = z[z.type == "ZONE_START"].groupby(key)["time[cycles since reset]"].min()
en = z[z.type == "ZONE_END"].groupby(key)["time[cycles since reset]"].max()
t = pd.DataFrame({"s": st, "e": en}).dropna().reset_index()
progs = t[t["zone name"] == "GU"][["run host ID", "trace id counter"]].drop_duplicates()
last = progs["trace id counter"].max()
progs = progs[progs["trace id counter"] == last]
rows = []
for _, p in progs.iterrows():
    sel = t[(t["run host ID"] == p["run host ID"]) & (t["trace id counter"] == last)]
    t0 = sel.s.min()
    for name, g in sel.groupby("zone name"):
        rows.append(
            {
                "prog": p["run host ID"],
                "zone": name,
                "start_min": (g.s.min() - t0) / 1e3,
                "start_max": (g.s.max() - t0) / 1e3,
                "end_min": (g.e.min() - t0) / 1e3,
                "end_max": (g.e.max() - t0) / 1e3,
                "dur_mean": ((g.e - g.s).mean()) / 1e3,
                "cores": len(g),
            }
        )
r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(len(progs), "expert programs in replay", last)
print(
    r.groupby("zone")[
        ["start_min", "start_max", "end_min", "end_max", "dur_mean", "cores"]
    ]
    .median()
    .sort_values("start_min")
    .round(1)
    .to_string()
)
fw = df[(df["zone name"] == "BRISC-FW") & (df.type == "ZONE_START")].copy()
fw["core"] = list(zip(fw.core_x, fw.core_y))
offs = []
for _, p in progs.iterrows():
    sel = t[(t["run host ID"] == p["run host ID"]) & (t["trace id counter"] == last)]
    cores = set(sel.core)
    f = fw[
        (fw["run host ID"] == p["run host ID"])
        & (fw["trace id counter"] == last)
        & fw.core.isin(cores)
    ]
    offs.append((sel.s.min() - f["time[cycles since reset]"].min()) / 1e3)
print(
    "FW start -> first zone, us: median",
    pd.Series(offs).median(),
    "min",
    min(offs),
    "max",
    max(offs),
)
