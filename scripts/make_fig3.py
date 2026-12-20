"""Figure 3 of the paper: concentration extrapolation (0.5-10 wt%) for the five held-out families.

Seed-averaged (42-46) predictions of PINN-GATv2 (thermal reference), PINN-GATv2 without penalties
and with all three penalties, against the target equation, at 25 degC and 10 1/s. The grey band
marks concentrations above the 5.0 wt% training range.

Usage:  python scripts/make_fig3.py --store outputs/results/store.pt \
                                    --smiles-csv data/hydrocolloid_smiles.csv --out figures
"""
import argparse, sys, os, numpy as np, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser()
ap.add_argument("--store", default="outputs/results/store.pt")
ap.add_argument("--smiles-csv", default="data/hydrocolloid_smiles.csv")
ap.add_argument("--out", default="figures")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import pinn_gatv2_benchmark as B
STORE, SMILES = args.store, args.smiles_csv
from safe_load import safe_load
mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": 1.2, "font.size": 11})
cfg = B.get_config("full"); cfg["smiles_csv"] = SMILES
df, g, _ = B.build_dataset(cfg); folds = B.make_folds(df)
st = safe_load(STORE, max_rounds=80)
M = "PINN-GATv2"
S = sorted({k[3] for k in st["probe"] if k[:3] == ("E1_main", M, "eta_A")})  # seeds 42-46 in the paper run
Cl = np.linspace(0.5, 10, 96)
fig, axs = plt.subplots(1, 5, figsize=(20, 4.2))
for ax, f in zip(axs, folds):
    N = int(df[df.polymer == f["test_polymer"]]["N"].iloc[0])
    ax.plot(Cl, B.target_equation(N, Cl, 25.0, 10.0, cfg["beta"]), "k-", lw=2.4, label="Target equation")
    for e, m, lab, c, ls in [("E5_penalties", "None (λ=0)", "No penalty", "#7f7f7f", "--"),
                             ("E1_main", M, "PINN-GATv2 (thermal reference)", "#1f77b4", "-"),
                             ("E5_penalties", "All three", "All penalties", "#d62728", "-.")]:
        ax.plot(Cl, np.mean([st["probe"][(e, m, "eta_A", s, f["k"])]["line_pred"] for s in S], 0),
                color=c, ls=ls, lw=2, label=lab)
    ax.axvspan(5, 10, color="0.92", zorder=0)
    ax.set_title(f"Fold {f['k']}: {f['test_polymer']}", fontsize=12, fontweight="bold"); ax.set_xlabel("C (wt%)")
    ax.grid(ls=":", color="#bbbbbb"); ax.set_axisbelow(True)
axs[0].set_ylabel("η (cP) at 25 °C, γ̇ = 10 s⁻¹")
axs[0].legend(loc="upper left", fontsize=9, frameon=True, edgecolor="k")
fig.tight_layout(); fig.savefig(os.path.join(args.out, "Fig3_extrapolation.png"), dpi=300); fig.savefig(os.path.join(args.out, "Fig3_extrapolation.pdf"))
print("saved")
