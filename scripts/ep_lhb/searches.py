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
