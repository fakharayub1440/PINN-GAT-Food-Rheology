@echo off
REM Train and evaluate PINN-GATv2 as in the paper, then draw Figure 3 (Windows).
cd /d "%~dp0.."
python pinn_gatv2_benchmark.py --mode full --smiles-csv data/hydrocolloid_smiles.csv --out outputs --device cpu || exit /b 1
python scripts\make_fig3.py --store outputs/results/store.pt --smiles-csv data/hydrocolloid_smiles.csv --out outputs/paper_figures
