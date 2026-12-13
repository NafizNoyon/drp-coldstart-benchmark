"""Supplementary figure: validation RMSE per epoch for GCNPath, DeepFusionCDR and HypergraphCDR (Review 1, Q1-012).
Also writes the summary table (selected epoch, epochs run, stop reason) used in the supplement."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from style import setup, panel, save, C, INK, INK2, GRAY, GRID, OUT  # noqa: E402

REPO = Path("/home/claude/work/repo/drp-coldstart-benchmark")
D = REPO / "data" / "deep_models" / "training_histories"
MODELS = [("GCNPATH", "GCNPath"), ("DEEPFUSIONCDR", "DeepFusionCDR"), ("HYPERGRAPHCDR", "HypergraphCDR")]
RUNS = [("STRICT_DOUBLE_BLIND_R1", "Strict R1", C[0], "-"), ("STRICT_DOUBLE_BLIND_R2", "Strict R2", C[1], "-"),
        ("STRICT_DOUBLE_BLIND_R3", "Strict R3", C[2], "-"), ("SCAFFOLD_DRUG_BLIND_R1", "Scaffold R1", INK, "--"),
        ("CELL_BLIND_R1", "Cell-blind R1", GRAY, "--")]
MAX_EPOCHS, PATIENCE = 30, 6


def load(model, run):
    d = pd.read_csv(D / f"{model}_{run}.csv")
    d.columns = [c.lower() for c in d.columns]
    v = [c for c in d.columns if "val" in c and "rmse" in c and "best" not in c][0]
    return d["epoch"].to_numpy(), d[v].to_numpy()


setup()
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharex=True)
rows = []
for ax, (m, name), letter in zip(axes, MODELS, "abc"):
    for run, label, col, ls in RUNS:
        e, v = load(m, run)
        best = int(e[v.argmin()])
        ax.plot(e, v, ls=ls, color=col, lw=0.9, label=label)
        ax.plot([best], [v.min()], "o", ms=3.2, color=col, mec="white", mew=0.4)
        stop = "epoch limit" if (len(e) == MAX_EPOCHS and len(e) - best < PATIENCE) else "early stopping"
        rows.append(dict(model=name, run=label, selected_epoch=best, epochs_run=len(e), min_val_rmse=round(float(v.min()), 3),
                         val_rmse_epoch1=round(float(v[0]), 3), stopped_by=stop))
    ax.axvline(MAX_EPOCHS, color=GRID, lw=0.8, zorder=0)
    ax.set_title(name, color=INK)
    ax.set_xlabel("Epoch")
    ax.set_xlim(0, 31)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi)
    panel(ax, letter, x=-0.2)
axes[0].set_ylabel("Validation RMSE (ln µM)")
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.legend(h, l, loc="lower center", ncol=5, handlelength=2.2, bbox_to_anchor=(0.5, 0.0))
save(fig, "FigS_deep_training_curves")
T = pd.DataFrame(rows)
T.to_csv(OUT / "FigS_deep_training_curves_summary.csv", index=False)
print(T.to_string(index=False))
