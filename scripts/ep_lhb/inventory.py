"""Inventory recording names, disambiguate same-day recordings and stage patch DA."""

from pathlib import Path
import os
import re
import pandas as pd
import shutil
from dmd_source import OUT, source

V = Path(os.environ.get("EP_ROOT", "/Volumes/Neurobio/MICROSCOPE/Shun/Project valence"))
CACHE = OUT / "cache"


def stage(src):
    CACHE.mkdir(exist_ok=True)
    dst = CACHE / src.name
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        tmp = dst.with_suffix(".partial")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
    return dst


def inventory():
    rows = []
    for folder in [
        *(V / "Recordings").iterdir(),
        *(V / "Recordings/Other opsins").iterdir(),
        *(V / "Recordings/Other recordings").iterdir(),
    ]:
        if not folder.is_dir():
            continue
        for p in folder.iterdir():
            m = re.match(r"^(\d{8})[-_](SL\d+|CM\d+)[-_](.*)", p.name, re.I)
            if not m:
                continue
            date, mouse, label = m.groups()
            event = re.search("random|reward|punish", label, re.I)
            rows.append(
                dict(
                    folder=str(folder.relative_to(V / "Recordings")),
                    session=p.name,
                    date=date,
                    animal=mouse.upper(),
                    task=event[0].lower() if event else "",
                    start="",
                    seconds=None,
                )
            )
    df = pd.DataFrame(rows)
    for idx, row in df[
        (
            df.duplicated(["animal", "date"], keep=False)
            & ~df.duplicated(["animal", "session"], keep=False)
        )
        | df.folder.str.endswith("DMD")
    ].iterrows():
        if not row.task:
            continue
        files = list((V / "Recordings" / row.folder / row.session).glob("*nidq.meta"))
        if len(files) == 1:
            meta = dict(
                line.split("=", 1)
                for line in files[0].read_text(errors="ignore").splitlines()
                if "=" in line
            )
            df.loc[idx, "start"] = meta.get("fileCreateTime", "")
            df.loc[idx, "seconds"] = float(meta.get("fileTimeSecs", "nan"))
    df = df.sort_values(["animal", "date", "start", "session"])
    df.to_csv(OUT / "inventory.csv", index=False)
    return df


def patch_files(df):
    ns, _ = source()
    pairs = []
    for mouse in ns["reward_animals"] + ns["punish_animals"]:
        g = df[
            (df.animal == mouse)
            & df.folder.str.endswith("DMD")
            & df.task.isin(["reward", "punish"])
        ]
        end = g[g.session.str.contains("(?:Reward|Punish)Patch_g", case=False)].index[
            -1
        ]
        for which, rec in zip(["previous", "patch"], g.loc[:end].tail(2).itertuples()):
            p = (
                V
                / "Recordings"
                / rec.folder
                / rec.session
                / ("analysis_" + rec.session + ".mat")
            )
            print(which, p.name, flush=True)
            pairs.append(
                dict(
                    animal=mouse,
                    which=which,
                    session=rec.session,
                    task=rec.task,
                    seconds=rec.seconds,
                    available=p.is_file(),
                )
            )
    pd.DataFrame(pairs).to_csv(OUT / "patch_sessions.csv", index=False)
    for rec in pairs:
        if rec["available"]:
            stage(
                V
                / "Recordings"
                / "202606-Photometry-DMD"
                / rec["session"]
                / ("analysis_" + rec["session"] + ".mat")
            )


def stage_maps():
    ns, _ = source()
    for animal in ns["ANIMALS_TO_LOAD"]:
        try:
            directory, path = ns["latest_results_entry"](animal)
        except FileNotFoundError as e:
            print(e)
            continue
        path = Path(path)
        dest = OUT / "maps" / animal / directory.name / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(animal, path.stat().st_size, flush=True)
        if not dest.exists() or dest.stat().st_size != path.stat().st_size:
            tmp = dest.with_suffix(".partial")
            shutil.copyfile(path, tmp)
            tmp.replace(dest)


if __name__ == "__main__":
    for file in [
        "Patch/Combined/combined_cells_20250722.mat",
        "Results/Summary-LastSessions/20250702/DAtrend_20250702_stim-withLick.mat",
        "Results/Summary-OptoPairDA/combined_animals_withiGluSnFR.mat",
        "Results/Summary-LastSessions/20250702/combined_animals_20250702.mat",
    ]:
        stage(V / file)
    patch_files(inventory())
    stage_maps()
