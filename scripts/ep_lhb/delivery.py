"""Recover observed event-to-cue times from the recording files, preserving missing clocks."""

from inventory import OUT, V, inventory, stage
from trials import load_events, cue_table
import numpy as np
import pandas as pd
import h5py
from scipy.io import loadmat


def times(path):
    fields = ["airpuffIdx", "waterIdx"]
    if h5py.is_hdf5(path):
        with h5py.File(path) as f:
            return {
                k: f[k][()].flatten()
                for k in fields
                if k in f and not f[k].attrs.get("MATLAB_empty", 0)
            }
    return {
        k: v.ravel()
        for k, v in loadmat(path, variable_names=fields).items()
        if k in fields
    }


def export(idx):
    c = cue_table(load_events())
    c = c[c.event.isin(["Stim", "Pair"]) & c.direction.notna()]
    merged = []
    for session, g in c.groupby("session"):
        paths = idx[idx.session == session]
        vals = {}
        for r in paths.itertuples():
            p = V / "Recordings" / r.folder / session / ("behavior_" + session + ".mat")
            if p.is_file():
                vals = times(stage(p))
                break
        if not vals:
            print("No clock", session, flush=True)
        for row in g.itertuples():
            ev = vals.get("waterIdx" if row.task == "reward" else "airpuffIdx")
            delay = np.nan
            if ev is not None:
                dt = (ev.astype(float) - row.CueTime) / 1e4
                valid = dt[(dt >= 0) & (dt < min(5, row.ITI - 2))]
                if len(valid):
                    delay = valid.min()
            merged.append((session, row.trial, row.CueTime, delay, ev is not None))
    out = pd.DataFrame(
        merged, columns=["session", "trial", "CueTime", "ttl_delay", "clock"]
    )
    out.to_csv(OUT / "delivery.csv", index=False)
    print(out.clock.value_counts())


if __name__ == "__main__":
    export(
        pd.read_csv(OUT / "inventory.csv")
        if (OUT / "inventory.csv").exists()
        else inventory()
    )
