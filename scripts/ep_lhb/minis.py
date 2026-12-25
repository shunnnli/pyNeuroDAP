"""Use the same mini detector on spontaneous and evoked windows."""

import pandas as pd
from dmd_source import OUT, source

if __name__ == "__main__":
    ns, run = source()
    sites = pd.read_csv(OUT / "hotspot_metrics_df.csv")
    ns.update(
        hotspot_metrics_df=sites,
        qc_hotspot_trace_cache=pd.read_pickle(OUT / "qc_hotspot_trace_cache.pkl"),
    )
    # Stage only the fitted cells' baseline pools. Only these and outputFs are used here.
    root = ns["RESULTS_ROOT"]
    import shutil

    for a, c in (
        sites[["animal", "cell"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        p = root / a / f"noise_cell{c}.mat"
        out = OUT / "maps" / a / p.name
        if p.is_file() and (not out.exists() or out.stat().st_size != p.stat().st_size):
            shutil.copyfile(p, out)
    ns["rc_baseline_mini_cache"], log = ns["load_rc_baseline_mini_data"](
        sites, OUT / "maps"
    )
    log.to_csv(OUT / "mini_log.csv", index=False)
    run(65)
    run(67)
    ns["hotspot_mini_comparison_df"].to_csv(OUT / "minis.csv", index=False)
