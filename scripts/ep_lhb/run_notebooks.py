"""Execute from any directory in a Jupyter environment with the python3 kernel."""

from pathlib import Path
import nbformat
from nbclient import NotebookClient


def execute():
    root = Path(__file__).resolve().parents[2]
    for stem in ["A_trajectory", "B_hotspots", "C_fixed_sign", "D_mini_events", "H6_outcome_feedback"]:
        p = root / "notebooks" / ("EP_LHb_" + stem + ".ipynb")
        n = nbformat.read(p, 4)
        NotebookClient(
            n,
            timeout=900 if stem == "D_mini_events" else 300,
            kernel_name="python3",
            resources={"metadata": {"path": str(p.parent)}},
        ).execute()
        nbformat.validate(n)
        nbformat.write(n, p)
        print("Executed", stem, flush=True)


if __name__ == "__main__":
    execute()
