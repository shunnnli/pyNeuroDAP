"""Replay measured hotspot waveforms in independent control windows of the same cell."""

import numpy as np
import pandas as pd
from dmd_source import source, OUT


def replay():
    ns, _ = source()
    cache = pd.read_pickle(OUT / "qc_hotspot_trace_cache.pkl")
    sites = pd.read_csv(OUT / "sites.csv")
    all_qc = pd.read_csv(OUT / "all_hotspot_pretype_df.csv")
    refs = ns["cell_control_reference"](all_qc, cache)
    rng = np.random.default_rng(666367)
    result = []
    for key, g in sites.groupby(list(ns["CELL_KEYS"])):
        ref = refs[key]
        if len(g) < 2 or not ref["charge_spread"] > 0:
            continue
        data = []
        for row in g.to_dict("records"):
            f = cache[ns["hotspot_trace_key"](row)]
            t = f["time_ms"]
            avg = ns["baseline_corrected_mean"](f["traces"], t)
            resp = avg[(t >= 5) & (t <= 50)]
            null = avg[(t >= 55) & (t <= 100)]
            if len(null) != len(resp):
                continue
            data.append((row, resp, null))
        if len(data) < 2:
            continue
        for i, (row, resp, _) in enumerate(data):
            if row["agree"] != 1:
                continue
            for amp in [0, 0.25, 0.5, 1]:
                for j in rng.choice([k for k in range(len(data)) if k != i], 4):
                    signal = data[j][2] + amp * resp
                    times = t[(t >= 5) & (t <= 50)]
                    density = ns["charge_density_pc_per_ms"](signal, times, (5, 50))
                    z = (density - ref["charge_centre"]) / ref["charge_spread"]
                    detected = z > ns["DETECTION_MIN_CHARGE_Z"]
                    result.append(
                        dict(
                            animal=row["animal"],
                            cell=row["cell"],
                            group=row["group"],
                            sign=int(np.sign(row["q"])),
                            scale=amp,
                            detected=detected,
                            peak=abs(row["q"]),
                            depth=row["final_depth"],
                        )
                    )
    frame = pd.DataFrame(result)
    frame.to_csv(OUT / "replay.csv", index=False)
    print(frame.groupby(["sign", "scale"]).detected.mean())


if __name__ == "__main__":
    replay()
