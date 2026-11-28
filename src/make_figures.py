"""Build the static figures embedded in the README.

Reuses the exact matplotlib/seaborn figures already executed in the EDA and
statistics notebooks (decoded from the .ipynb outputs), and generates the
readmission-by-age chart, which exists only as an interactive plotly figure there.

Model figures (confusion matrices, ROC/PR, calibration, feature importance) are
written by `src/train_model.py`, not here, so they always match the saved model.

Output: images/*.png

Run:  python src/make_figures.py
"""

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
IMAGE_DIR = PROJECT_ROOT / "images"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "diabetes_clean.csv"

# (notebook, code-cell index among code cells, 1-based, output index, filename)
# Cell numbers were mapped from the executed notebooks. When a cell produces
# several PNGs, output index picks which one (0 = first).
EXTRACT = [
    ("01_eda", 4, 0, "target_distribution.png"),
    ("01_eda", 5, 0, "age_distribution.png"),
    ("01_eda", 7, 0, "prior_utilization.png"),
    ("01_eda", 12, 0, "prior_use_rates.png"),
    ("01_eda", 13, 0, "correlation_heatmap.png"),
    ("02_statistics", 3, 0, "discharge_rates.png"),
]


def extract_notebook_figures() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    for nb_name, cell_no, out_idx, filename in EXTRACT:
        nb = json.loads((NOTEBOOK_DIR / f"{nb_name}.ipynb").read_text())
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        cell = code_cells[cell_no - 1]
        pngs = [(output.get("data") or {}).get("image/png")
                for output in cell.get("outputs", [])]
        pngs = [p for p in pngs if p]
        png_b64 = pngs[out_idx]
        (IMAGE_DIR / filename).write_bytes(base64.b64decode(png_b64))
        print(f"extracted {nb_name} cell{cell_no}[{out_idx}] -> images/{filename}")


def readmission_by_age() -> None:
    df = pd.read_csv(DATA_PATH, keep_default_na=False)
    order = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
             "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
    rates = df.groupby("age")["readmitted_30_days"].mean().mul(100).reindex(order)
    fig, ax = plt.subplots(figsize=(8, 4))
    rates.plot.bar(ax=ax, color="#c0392b")
    ax.set_title("30-day readmission rate by age band (%)")
    ax.set_xlabel("Age band")
    ax.set_ylabel("Readmission %")
    ax.tick_params(axis="x", rotation=30)
    for i, v in enumerate(rates.values):
        ax.text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "readmission_by_age.png", dpi=120)
    plt.close(fig)
    print("generated images/readmission_by_age.png")


def main() -> None:
    extract_notebook_figures()
    readmission_by_age()


if __name__ == "__main__":
    main()
