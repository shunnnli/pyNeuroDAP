"""Read adaptive searches separately from dedicated repeated hotspot scans."""

from dmd_source import OUT, source
from pyNeuroDAP.slice import _nested_index as at
import pandas as pd
import numpy as np


def extract():
    ns, run = source()
    run(38)
    spots = []
    for name in sorted(ns["ANIMALS_TO_LOAD"]):
        paths = sorted((OUT / "maps" / name).glob("Results-*/cells_DMD*.mat"))
        if not paths:
            continue
        path = paths[-1]
        mouse = path.parents[1].name
        print(mouse, flush=True)
        if ns["EXCLUDE_ANIMALS"] and mouse in ns["ANIMALS_TO_EXCLUDE"]:
            continue
        df = ns["ndap"].load_cells_table(path)
        for _, r in df.iterrows():
            rm = r["Response map"]
            for i, (epoch, v) in enumerate(zip(r.Epochs, r.Vhold)):
                if "hotspot" in epoch.lower() or not abs(v + 35) <= 3:
                    continue
                for di, dep in enumerate(np.atleast_1d(at(rm["depths"], i))):

                    def entry(field):
                        return at(at(rm.get(field), i), di)

                    seq = np.atleast_1d(entry("spotSequence"))
                    if not np.issubdtype(seq.dtype, np.floating):
                        continue
                    hs = entry("hotspot")
                    z = np.atleast_1d(entry("chargeExcessZ"))
                    box = entry("spotLocation")
                    for j, n in zip(
                        *np.unique(
                            seq[np.isfinite(seq)].astype(int) - 1, return_counts=True
                        )
                    ):
                        if j < 0:
                            continue
                        flag = np.asarray(at(hs, j))
                        ok = (
                            flag.dtype.kind in "bfiu"
                            and flag.dtype != np.uint64
                            and flag.size > 0
                        )
                        score = z[j] if j < len(z) and z[j] is not None else np.nan
                        loc = (
                            box[:, j]
                            if np.ndim(box) == 2
                            and box.shape[0] == 4
                            and box.shape[1] > j
                            else [np.nan] * 4
                        )
                        spots.append(
                            [
                                mouse,
                                r.Cell,
                                i,
                                epoch,
                                dep,
                                j,
                                n,
                                int(np.any(flag)) if ok else np.nan,
                                score,
                                *loc,
                            ]
                        )
    out = pd.DataFrame(
        spots,
        columns="animal cell search epoch depth spot visits detected z x1 x2 y1 y2".split(),
    )
    out.to_csv(OUT / "attempts.csv", index=False)
    print(out.groupby("animal").detected.agg(["size", "count", "mean"]))


if __name__ == "__main__":
    extract()


def polarity(response=(10.0, 45.0), smooth=10):
    """Polarity of every spot the adaptive search tested, flagged or dropped.

    The search stores one current trace per visit to a spot. Visits are averaged, then the trace is levelled on its pre-stimulus
    median and smoothed over 1 ms, and its inhibitory (outward) and excitatory (inward)
    peaks are read in the response window. Writes search_polarity.csv.
    """
    ns, run = source()
    run(38)
    rows = []
    kernel = np.ones(smooth) / smooth
    for name in sorted(ns["ANIMALS_TO_LOAD"]):
        paths = sorted((OUT / "maps" / name).glob("Results-*/cells_DMD*.mat"))
        if not paths or (ns["EXCLUDE_ANIMALS"] and name in ns["ANIMALS_TO_EXCLUDE"]):
            continue
        df = ns["ndap"].load_cells_table(paths[-1])
        for _, r in df.iterrows():
            rm = r["Response map"]
            for i, (epoch, v) in enumerate(zip(r.Epochs, r.Vhold)):
                if "hotspot" in epoch.lower() or not abs(v + 35) <= 3:
                    continue
                for di, dep in enumerate(np.atleast_1d(at(rm["depths"], i))):
                    traces = np.ravel(at(at(rm.get("currentMap"), i), di))
                    flags = np.ravel(at(at(rm.get("hotspot"), i), di))
                    z = np.atleast_1d(at(at(rm.get("chargeExcessZ"), i), di))
                    for j, y in enumerate(traces):
                        y = np.asarray(y, float)
                        # A spot visited more than once holds one column per visit. Untested spots hold no trace.
                        if y.shape[0] != 1301 or j >= len(z) or j >= len(flags):
                            continue
                        y = y.reshape(1301, -1).mean(1)
                        flag = np.asarray(flags[j])
                        if flag.dtype.kind not in "bfiu" or flag.size == 0:
                            continue
                        t = np.linspace(-30, 100, y.size)
                        y = np.convolve(y - np.median(y[t < 0]), kernel, mode="same")
                        w = y[(t >= response[0]) & (t <= response[1])]
                        rows.append([name, r.Cell, i, dep, j, int(np.any(flag)), z[j], w.max(), -w.min()])
    out = pd.DataFrame(rows, columns="animal cell search depth spot detected z inhibitory excitatory".split())
    out.to_csv(OUT / "search_polarity.csv", index=False)
    return out
