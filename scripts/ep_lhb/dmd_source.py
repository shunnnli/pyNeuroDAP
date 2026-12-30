"""Reuse the existing Shun DMD notebook's extraction, QC and group definitions."""

import json
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Results/ep_lhb"
OUT.mkdir(parents=True, exist_ok=True)


def source():
    notebook = json.loads((ROOT / "notebooks/Shun_dmd_analysis.ipynb").read_text())
    # Stable identifiers prevent accidental execution of unrelated cells after reordering.
    ids = {
        3: "1e3d2de8",
        4: "0babbe99",
        6: "ea8e468c",
        7: "cd9f87af",
        9: "6b29fa87",
        10: "fe02608d",
        11: "96ef2967",
        13: "147e5319",
        14: "607a2d31",
        15: "5ebe7670",
        16: "380171ce9e24",
        19: "4682b719",
        21: "cb57a42f",
        31: "02670a2f",
        38: "40bd604e",
        39: "ee0a3dd9",
        40: "5c73e9a4",
        65: "e795daf0",
        67: "hotspot-mini-detection",
    }
    by_id = {c.get("id"): c for c in notebook["cells"] if c["cell_type"] == "code"}
    cells = {i: "".join(by_id[key]["source"]) for i, key in ids.items()}
    ns = {"display": print}

    def run(i, *, outward_max_pa=None):
        code = cells[i]
        if outward_max_pa is not None:
            import re
            if i != 65:
                raise ValueError("Amplitude override requires the detector setup cell")
            code, count = re.subn(r"(?m)^MINI_IPSC_MAX_AMPLITUDE_PA\s*=.*$",
                                  f"MINI_IPSC_MAX_AMPLITUDE_PA = {float(outward_max_pa)!r}", code)
            if count != 1:
                raise ValueError("Expected exactly one outward limit setting")
        exec(compile(code, f"Shun_dmd_analysis.ipynb[{i}]", "exec"), ns)

    for i in [3, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16]:
        run(i)
        if "EP_ROOT" in os.environ:
            if i == 6:
                ns["RESULTS_ROOT"] = Path(os.environ["EP_ROOT"]) / "Patch/from_DC_PLOM"
            if i == 14:
                ns["PHOTOMETRY_ROOT"] = (
                    Path(os.environ["EP_ROOT"]) / "Recordings/202606-Photometry-DMD"
                )
    if ns["CONTRIBUTION_METRIC"] != "peak" or ns["TARGET_VHOLD_MV"] != -35:
        raise ValueError(
            "Check source DMD settings before running the -35 mV peak analysis"
        )
    return ns, run


if __name__ == "__main__":
    ns, run = source()
    run(19)
    for key in [
        "all_hotspot_base_df",
        "all_analysis_base_log_df",
        "all_hotspot_trace_cache",
    ]:
        pd.to_pickle(ns[key], OUT / (key + ".pkl"))
    run(31)
    for key in [
        "sweep_qc_df",
        "sweep_qc_log_df",
        "qc_hotspot_base_df",
        "qc_hotspot_trace_cache",
    ]:
        pd.to_pickle(ns[key], OUT / (key + ".pkl"))
    for i in [38, 39, 40]:
        run(i)
    for key in ["hotspot_metrics_df", "all_hotspot_pretype_df", "analysis_log_df"]:
        ns[key].to_csv(OUT / (key + ".csv"), index=False)
    animals = list(dict.fromkeys(ns["reward_animals"] + ns["punish_animals"]))
    cache, loaded, errors = ns["load_patch_photometry_data"](animals)
    loaded.to_csv(OUT / "patch_loaded.csv", index=False)
    errors.to_csv(OUT / "patch_errors.csv", index=False)
    if not errors.empty:
        print("Unavailable DA sessions, kept for map-only analyses", errors)
    pd.to_pickle(cache, OUT / "patch.pkl")
