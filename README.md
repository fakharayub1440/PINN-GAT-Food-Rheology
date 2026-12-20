# Predicting Apparent Viscosity of Food Hydrocolloids from Molecular Graphs with Physics-Informed Graph Attention Networks: A Synthetic Benchmark Study

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-ee4c2c.svg)
![PyG 2.8](https://img.shields.io/badge/PyG-2.8-3C2179.svg)

Official code and data for the paper

> **Predicting Apparent Viscosity of Food Hydrocolloids from Molecular Graphs with Physics-Informed Graph Attention Networks: A Synthetic Benchmark Study**
> Muhammad Kashif Khattak, Adnan Idris, Fakhar Ayub, Samira Kanwal, Muhammad Faran Majeed, Tahir Saleem, Irfan Javid, Junaid Rashid
> *Journal of Food Engineering* (under review), 2026.

<p align="center">
  <img src="figures/framework.png" width="900" alt="PINN-GATv2 framework">
</p>

## Overview

PINN-GATv2 maps the molecular graph of a hydrocolloid repeat unit and three process variables to apparent viscosity η(C, T, γ̇):

- **Graph encoder.** GATv2 attention layers that receive the RDKit bond order of each edge, followed by per-graph GraphNorm and global sum pooling.
- **Process branch.** An MLP over concentration C, temperature T and shear rate γ̇, fused with the graph embedding by a Hadamard product.
- **Physics-informed loss.** Mean squared error on the standardized target plus soft derivative penalties computed by automatic differentiation. The reference setting is λ_T = 0.10 and λ_γ = λ_C = 0.

The benchmark contains 2,500 synthetic apparent-viscosity points for five hydrocolloid families: Xanthan Gum, Sodium Alginate, Pectin, Kappa-Carrageenan and Guar Gum. The model is evaluated by **leave-one-polymer-family-out cross-validation** with five training seeds (42–46).

## Repository structure

```
PINN-GAT-Food-Rheology/
├── pinn_gatv2_benchmark.py      # data, model, training, evaluation (single entry point; the code of the paper run)
├── data/
│   ├── hydrocolloid_smiles.csv  # SMILES of the five repeat units
│   ├── benchmark_dataset.csv    # the 2,500-point dataset (seed 42), both targets
│   ├── graph_attributes.csv     # RDKit graph attributes of the five repeat units (Table 1)
│   └── fold_assignments.csv     # held-out family of each of the five folds
├── results/
│   └── runs.csv                 # PINN-GATv2 results: one row per experiment x setting x fold x seed
├── scripts/
│   ├── make_fig3.py             # Figure 3: concentration extrapolation
│   ├── safe_load.py             # safe loader for store.pt (weights_only=True)
│   ├── run_all.sh               # full run (Linux/macOS)
│   └── run_all.bat              # full run (Windows)
├── figures/
│   └── framework.png            # Figure 1 (model overview)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

```bash
git clone https://github.com/fakharayub1440/PINN-GAT-Food-Rheology.git
cd PINN-GAT-Food-Rheology

conda create -n pinn-gat python=3.11 -y
conda activate pinn-gat

# 1) PyTorch for your platform (CPU shown; see https://pytorch.org for CUDA builds)
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
# 2) everything else
pip install -r requirements.txt
```

## Quick start (smoke test)

This runs every experiment with 4 epochs and one seed, to check the installation.

```bash
python pinn_gatv2_benchmark.py --mode quick --smiles-csv data/hydrocolloid_smiles.csv --out outputs_quick --device cpu
```

## Full run

```bash
bash scripts/run_all.sh          # Windows: scripts\run_all.bat
```

- **Run time.** The paper's full run took about 9–10 h on one desktop Intel Core CPU.
- **Resuming.** The script saves after every experiment. If you start the same command again, it skips the finished `(experiment, model, target, fold, seed)` rows.
- **Reproducibility.** Data generation, folds and training use fixed seeds. Small numerical differences can occur with other library versions or hardware.

## Results in `results/runs.csv`

| `experiment` | What it holds | Paper |
|---|---|---|
| `E1_main` | PINN-GATv2, primary target, λ_T = 0.10 | Tables 3–4, Abstract |
| `E3_targetB` | PINN-GATv2 on the second target | §6.2 |
| `E3_controls` | PINN-GATv2 with shuffled graph topology | §6.2 |
| `E4_ablation` | Ablation rungs A, B, C and E (rung D is `E1_main`) | Table 5 |
| `E5_penalties` | Derivative-penalty combinations | §6.3 |
| `E6_sweep` | λ_T sweep | §6.3 |

Each row gives R², MAE, RMSE, the physical-constraint violation rates, the training time and the parameter count for one fold and one seed.

## Main result (primary target, five folds × five seeds)

| Model | R² | MAE (cP) | RMSE (cP) |
|---|---|---|---|
| PINN-GATv2 | 0.934 ± 0.009 | 116.3 ± 12.1 | 199.0 ± 11.6 |

Values are the mean ± SD across seeds of the five-fold mean. The benchmark is synthetic, and the model has not been validated on rheometer measurements.

## Command-line options

| Option | Meaning |
|---|---|
| `--mode {quick,full}` | `full` = paper setting (100 epochs, seeds 42–46); `quick` = smoke test |
| `--smiles-csv PATH` | SMILES file (`Name,SMILES`) |
| `--out DIR` | output folder |
| `--device {auto,cpu,cuda}` | training device (the paper used `cpu`) |
| `--epochs N`, `--seeds S ...` | override epochs or seeds |
| `--speed-test` | time PINN-GATv2 training on CPU/GPU and exit |

## Citation

```bibtex
@article{khattak2026pinngatv2,
  title   = {Predicting Apparent Viscosity of Food Hydrocolloids from Molecular Graphs with Physics-Informed Graph Attention Networks: A Synthetic Benchmark Study},
  author  = {Khattak, Muhammad Kashif and Idris, Adnan and Ayub, Fakhar and Kanwal, Samira and Majeed, Muhammad Faran and Saleem, Tahir and Javid, Irfan and Rashid, Junaid},
  journal = {Journal of Food Engineering},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Contact

For questions about the code, please open a GitHub issue.
