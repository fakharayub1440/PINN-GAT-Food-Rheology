# -*- coding: utf-8 -*-
"""
pinn_gatv2_benchmark.py

PINN-GATv2: physics-informed graph attention network for the apparent viscosity of
food hydrocolloids, and the full synthetic benchmark of the paper

    "Predicting Apparent Viscosity of Food Hydrocolloids from Molecular Graphs with
     Physics-Informed Graph Attention Networks: A Synthetic Benchmark Study"
    (Journal of Food Engineering, under review).

One file runs every experiment of the paper from the SMILES strings:
  * data generation      2,500 synthetic apparent-viscosity points (5 families x 500), seed 42;
                         primary target (Target A, atom count N) and second target
                         (Target B, twice the ring-atom count)
  * evaluation protocol  five-fold leave-one-polymer-family-out cross-validation
                         (GroupKFold), seeds 42-46; ablation and lambda sweep use seeds 42-44
  * model selection      for PINN-GATv2, PINN-GIN, PINN-Transformer and PINN-MPNN, the hidden
                         width and one architecture-specific setting are chosen per outer fold
                         on an inner validation family (the test family is never used):
                           GATv2, Transformer : hidden {32, 64} x heads {2, 4}
                           GIN                : hidden {32, 64} x learnable epsilon {no, yes}
                           MPNN               : hidden {32, 64} x aggregation {mean, sum}
                         PINN-GAT (original GAT layers, no bond order) uses one fixed setting
                         (hidden 32, two first-layer heads)
  * baselines            Random Forest, SVR and MLP on sum-pooled atom descriptors + process
                         variables; atom-count (N-only), process-only and shuffled-topology
                         controls
  * ablation             configurations A-E (incl. PINN-GATv2 without bond-order edge features)
  * derivative penalties five penalty settings and the thermal-weight sweep
                         lambda_T in {0, 0.01, 0.05, 0.10, 0.50, 1.00}
  * statistics           paired two-sided Wilcoxon signed-rank tests over the matched
                         fold-seed runs (reported as exploratory in the paper)

Reference objective of PINN-GATv2: MSE on the standardized target + soft derivative
penalties computed by automatic differentiation, lambda_T = 0.10, lambda_gamma = lambda_C = 0.
Training: Adam (lr 2e-3, weight decay 1e-4), cosine schedule, batch size 32, 100 epochs,
no early stopping; evaluation once after the final epoch.

Usage
    python pinn_gatv2_benchmark.py --mode quick --smiles-csv data/hydrocolloid_smiles.csv --out outputs_quick
    python pinn_gatv2_benchmark.py --mode full  --smiles-csv data/hydrocolloid_smiles.csv --out outputs

The run resumes: finished (model, fold, seed) rows in <out>/results/runs.csv are skipped
when the same command is started again.

Outputs (inside --out)
    data/       benchmark_dataset.csv and graph_attributes.csv (RDKit)
    results/    runs.csv (one row per experiment x model x target x fold x seed),
                selection.csv (inner-validation model selection), store.pt (predictions,
                histories, probe curves), checkpoints/
    tables/     summary tables as CSV, Markdown and a three-line DOCX
    figures/    diagnostic figures (PDF and 600-dpi PNG)
    key_facts.json, run_log.txt (environment, configuration, timing)

The optional --previous-results argument imports, from an earlier full run of this code with
the same data, folds and seeds, the rows that do not depend on the tuned graph encoders
(RF, SVR, MLP, N-only, process-only) and the fixed-setting encoder runs (E1_default, incl.
PINN-GAT), instead of training them again. Without it, every model is trained in this run.

Implementation notes
  1. GraphNorm receives the batch vector, i.e. each molecule is normalized separately.
  2. Each molecular graph is encoded once per optimization step and its embedding is indexed
     for every sample of that molecule (identical to re-encoding per sample, ~30x faster).
"""

# %% ---------------------------------------------------------------- imports
import argparse
import copy
import json
import os
import platform
import random
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import (GATConv, GATv2Conv, GINConv, GraphNorm, NNConv,
                                TransformerConv, global_add_pool,
                                global_mean_pool)

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import (confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# %% ---------------------------------------------------------- configuration
# SMILES exactly as stored in 01_Data/hydrocolloid_smiles.csv (order matters:
# it fixes the random sampling order and therefore the dataset).
SMILES_ORIGINAL = {
    "Pectin": "CC(=O)OC1C(O)C(OC)OC(C(=O)O)C1O",
    "Xanthan Gum": "CC1OC(OC2C(CO)OC(O)C(O)C2O)C(O)C(O)C1O",
    "Guar Gum": "OCC1OC(O)C(O)C(O)C1OC2OC(CO)C(O)C(O)C2O",
    "Sodium Alginate": "O=C(O)C1OC(O)C(O)C(O)C1O",
    "Kappa-Carrageenan": "OS(=O)(=O)OC1C(O)C(OC2OC(CO)C(O)C(O)C2O)OC(CO)C1O",
}
# Optional: carboxylate / sulfate drawn in their ionised form (counter-ions
# omitted, so heavy-atom counts and therefore the target are unchanged).
SMILES_IONISED = {
    "Pectin": "CC(=O)OC1C(O)C(OC)OC(C(=O)[O-])C1O",
    "Xanthan Gum": "CC1OC(OC2C(CO)OC(O)C(O)C2O)C(O)C(O)C1O",
    "Guar Gum": "OCC1OC(O)C(O)C(O)C1OC2OC(CO)C(O)C(O)C2O",
    "Sodium Alginate": "O=C([O-])C1OC(O)C(O)C(O)C1O",
    "Kappa-Carrageenan": "[O-]S(=O)(=O)OC1C(O)C(OC2OC(CO)C(O)C(O)C2O)OC(CO)C1O",
}
SHORT = {"Pectin": "Pectin", "Xanthan Gum": "Xanthan", "Guar Gum": "Guar",
         "Sodium Alginate": "Alginate", "Kappa-Carrageenan": "κ-Carrageenan"}
NODE_FEATURES = ["Atomic number", "Degree", "Hybridisation", "Aromaticity",
                 "Formal charge", "Total valence"]
PROCESS_FEATURES = ["Concentration", "Temperature", "Shear rate"]
PROPOSED = "GATv2"
GNN_TYPES = ["GATv2", "GIN", "MPNN", "Transformer"]      # E1 benchmark encoders
GNN_ALL = GNN_TYPES + ["GAT"]                             # "GAT" = previous PINN-GAT encoder
GRIDS = {
    "GATv2": [dict(hidden=h, heads=k) for h in (32, 64) for k in (2, 4)],
    "Transformer": [dict(hidden=h, heads=k) for h in (32, 64) for k in (2, 4)],
    "GIN": [dict(hidden=h, train_eps=e) for h in (32, 64) for e in (False, True)],
    "MPNN": [dict(hidden=h, aggr=a) for h in (32, 64) for a in ("mean", "add")],
}
DEFAULTS = {"GATv2": dict(hidden=32, heads=2), "Transformer": dict(hidden=32, heads=2),
            "GIN": dict(hidden=32, train_eps=False), "MPNN": dict(hidden=32, aggr="mean"),
            "GAT": dict(hidden=32, heads=2)}


def get_config(mode):
    cfg = dict(
        mode=mode,
        smiles_set="original",
        n_per_polymer=500,
        data_seed=42,              # identical to the original notebook
        beta=15.0,
        C_range=(0.5, 5.0), T_range=(20.0, 80.0), G_range=(1.0, 100.0),
        epochs=100,                # manuscript value
        batch_size=32, lr=2e-3, weight_decay=1e-4,
        lambda_T=0.10,             # baseline thermal penalty weight
        seeds=[42, 43, 44, 45, 46],
        sweep_seeds=[42, 43, 44],  # lambda sweep (E6) and ablation ladder (E4)
        lambda_sweep=[0.0, 0.01, 0.05, 0.10, 0.50, 1.00],
        ig_steps=32, ig_samples=100,
        landscape_grid=31, landscape_subset=512,
        extrap_points=100,         # out-of-range samples per family (5 < C <= 10)
        extrap_C_max=10.0,
        latency_reps=300,
    )
    if mode == "quick":
        cfg.update(epochs=4, seeds=[42], sweep_seeds=[42],
                   lambda_sweep=[0.0, 0.10, 1.00], ig_steps=8, ig_samples=20,
                   landscape_grid=9, landscape_subset=128, latency_reps=20)
    return cfg


# %% ------------------------------------------------------------- utilities
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    return dict(R2=float(r2_score(y_true, y_pred)),
                MAE=float(mean_absolute_error(y_true, y_pred)),
                RMSE=float(np.sqrt(mean_squared_error(y_true, y_pred))))


try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        try:
            print(s, flush=True)
        except Exception:
            try:
                print(s.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8", errors="replace"), flush=True)
            except Exception:
                pass
        self.f.write(s + "\n")
        self.f.flush()


# %% ------------------------------------------------------ molecular graphs
def mol_graph(smiles):
    """Six atom features and bidirectional bond edges, as in the notebook."""
    mol = Chem.MolFromSmiles(smiles)
    feats = [[float(a.GetAtomicNum()), float(a.GetDegree()),
              float(a.GetHybridization()), 1.0 if a.GetIsAromatic() else 0.0,
              float(a.GetFormalCharge()), float(a.GetTotalValence())]
             for a in mol.GetAtoms()]
    ei, ea = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ei += [[i, j], [j, i]]
        ea += [[b.GetBondTypeAsDouble()]] * 2
    return Data(x=torch.tensor(feats, dtype=torch.float),
                edge_index=torch.tensor(ei, dtype=torch.long).t().contiguous(),
                edge_attr=torch.tensor(ea, dtype=torch.float)), mol


def graph_attributes(name, smiles):
    g, mol = mol_graph(smiles)
    N = mol.GetNumAtoms()
    D = Chem.GetDistanceMatrix(mol)
    ring_atoms = sum(a.IsInRing() for a in mol.GetAtoms())
    return {
        "Hydrocolloid": name, "SMILES": smiles,
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "Heavy atoms N": N, "Bonds": mol.GetNumBonds(),
        "Directed edges": int(g.edge_index.shape[1]),
        "Rings": mol.GetRingInfo().NumRings(),
        "Ring atoms": ring_atoms,
        "Branch atoms (deg>=3)": sum(a.GetDegree() >= 3 for a in mol.GetAtoms()),
        "Wiener index": int(D.sum() / 2),
        "Net formal charge": int(sum(a.GetFormalCharge() for a in mol.GetAtoms())),
        "Sum total valence": int(sum(a.GetTotalValence() for a in mol.GetAtoms())),
        "MW (g/mol)": round(Descriptors.MolWt(mol), 2),
    }


def shuffle_topology(g, rng):
    """Control: same nodes, node features and edge count; random connectivity.
    A random spanning tree keeps the graph connected; the remaining edges are
    drawn at random without duplicates or self-loops."""
    n = g.num_nodes
    m = g.edge_index.shape[1] // 2
    order = rng.permutation(n)
    edges = set()
    for k in range(1, n):
        a, b = int(order[k]), int(order[rng.integers(0, k)])
        edges.add((min(a, b), max(a, b)))
    while len(edges) < m:
        a, b = rng.integers(0, n, size=2)
        if a != b:
            edges.add((int(min(a, b)), int(max(a, b))))
    attrs = g.edge_attr[::2, 0].numpy().copy()
    rng.shuffle(attrs)
    ei, ea = [], []
    for (a, b), w in zip(sorted(edges), attrs):
        ei += [[a, b], [b, a]]
        ea += [[float(w)]] * 2
    return Data(x=g.x.clone(),
                edge_index=torch.tensor(ei, dtype=torch.long).t().contiguous(),
                edge_attr=torch.tensor(ea, dtype=torch.float))


# %% --------------------------------------------------------------- dataset
def target_equation(S, C, T, G, beta):
    """eta = S * beta * C^1.8 / (log10(T) * log10(gamma + 1)), T in degC as in
    the original benchmark. S = heavy-atom count N (target A) or a
    connectivity-only descriptor (target B)."""
    return S * beta * C ** 1.8 / (np.log10(T) * np.log10(G + 1.0))


def load_smiles_csv(path):
    """Reads hydrocolloid_smiles.csv (columns Name, SMILES), keeping file order."""
    raw = pd.read_csv(path)
    name_col = next(c for c in raw.columns if c.strip().lower() in ("name", "polymer", "hydrocolloid"))
    smi_col = next(c for c in raw.columns if c.strip().lower() in ("smiles", "canonical_smiles", "structure"))
    out = {str(r[name_col]).strip(): str(r[smi_col]).strip() for _, r in raw.iterrows()}
    for n, s in out.items():
        if Chem.MolFromSmiles(s) is None:
            raise ValueError(f"Invalid SMILES for {n}: {s}")
    return out


def build_dataset(cfg):
    """Replicates notebook cell 24: seed 42, polymers in CSV order, 500
    uniform samples each, drawn as C-array, T-array, gamma-array."""
    if cfg.get("smiles_csv"):
        smiles = load_smiles_csv(cfg["smiles_csv"])
    else:
        smiles = SMILES_IONISED if cfg["smiles_set"] == "ionised" else SMILES_ORIGINAL
    np.random.seed(cfg["data_seed"])
    rows, graphs, attrs = [], {}, []
    for name, smi in smiles.items():
        g, mol = mol_graph(smi)
        graphs[name] = g
        a = graph_attributes(name, smi)
        attrs.append(a)
        n = cfg["n_per_polymer"]
        C = np.random.uniform(*cfg["C_range"], n)
        T = np.random.uniform(*cfg["T_range"], n)
        G = np.random.uniform(*cfg["G_range"], n)
        yA = target_equation(a["Heavy atoms N"], C, T, G, cfg["beta"])
        yB = target_equation(2 * a["Ring atoms"], C, T, G, cfg["beta"])
        for i in range(n):
            rows.append(dict(polymer=name, C=C[i], T=T[i], gamma=G[i],
                             N=a["Heavy atoms N"], S_B=2 * a["Ring atoms"],
                             eta_A=yA[i], eta_B=yB[i]))
    return pd.DataFrame(rows), graphs, pd.DataFrame(attrs)


def make_folds(df):
    """Leave-one-polymer-family-out split, identical call to the notebook."""
    gkf = GroupKFold(n_splits=5)
    folds = []
    for k, (tr, te) in enumerate(gkf.split(df, groups=df["polymer"]), 1):
        folds.append(dict(k=k, train_idx=tr, test_idx=te,
                          test_polymer=df.iloc[te]["polymer"].iloc[0],
                          train_polymers=sorted(df.iloc[tr]["polymer"].unique())))
    return folds


class FoldData:
    """Scaled tensors for one fold. Scalers are fitted on training rows only."""

    def __init__(self, df, fold, graphs, polymer_order, target="eta_A",
                 scale_target=True, graph_override=None):
        tr, te = fold["train_idx"], fold["test_idx"]
        self.fold = fold
        self.target = target
        self.proc_scaler = MinMaxScaler().fit(df.iloc[tr][["C", "T", "gamma"]].values)
        y_tr = df.iloc[tr][[target]].values
        self.scale_target = scale_target
        self.y_scaler = StandardScaler().fit(y_tr) if scale_target else None
        self.n_scaler = MinMaxScaler().fit(df.iloc[tr][["N"]].values)
        self.polymer_order = polymer_order
        gsrc = graph_override if graph_override is not None else graphs
        self.train_names = [p for p in polymer_order if p in fold["train_polymers"]]
        self.test_names = [fold["test_polymer"]]
        self.train_batch = Batch.from_data_list([gsrc[p] for p in self.train_names])
        self.test_batch = Batch.from_data_list([gsrc[p] for p in self.test_names])
        self.N_of = df.groupby("polymer")["N"].first().to_dict()
        self.tr = self._tensors(df.iloc[tr], self.train_names)
        self.te = self._tensors(df.iloc[te], self.test_names)

    def y_fwd(self, y):
        return self.y_scaler.transform(y) if self.scale_target else y

    def y_inv(self, y):
        y = np.asarray(y).reshape(-1, 1)
        return self.y_scaler.inverse_transform(y) if self.scale_target else y

    def proc_tensor(self, C, T, G):
        p = self.proc_scaler.transform(np.column_stack([C, T, G]))
        return torch.tensor(p, dtype=torch.float)

    def n_tensor(self, names):
        n = np.array([[self.N_of[p]] for p in names], dtype=float)
        return torch.tensor(self.n_scaler.transform(n), dtype=torch.float)

    def _tensors(self, sub, names):
        idx = {p: i for i, p in enumerate(names)}
        y = sub[[self.target]].values
        return dict(
            proc=torch.tensor(self.proc_scaler.transform(sub[["C", "T", "gamma"]].values),
                              dtype=torch.float),
            y=torch.tensor(self.y_fwd(y), dtype=torch.float),
            y_raw=y.ravel(),
            gidx=torch.tensor([idx[p] for p in sub["polymer"]], dtype=torch.long),
            nval=self.n_tensor(names),
        )


# %% ----------------------------------------------------------------- models
class GraphEncoder(nn.Module):
    """proj(6->h) -> GraphNorm -> two message-passing layers (h -> h -> 64) -> pooling.
    With the DEFAULTS settings every encoder is built exactly as in pinn_gnn_benchmark.py
    (same layers in the same order, so the same seed gives the same initial weights)."""

    def __init__(self, gnn_type="GATv2", pool="sum", use_norm=True, hidden=32, heads=2,
                 train_eps=False, aggr="mean", use_edge=True):
        super().__init__()
        self.gnn_type, self.pool, self.use_norm = gnn_type, pool, use_norm
        h = hidden
        self.use_edge = use_edge and gnn_type in ("GATv2", "MPNN")
        self.proj = nn.Linear(6, h)
        self.norm = GraphNorm(h) if use_norm else None
        if gnn_type == "GATv2":
            ed = 1 if self.use_edge else None
            self.gnn1 = GATv2Conv(h, h, heads=heads, concat=False, edge_dim=ed)
            self.gnn2 = GATv2Conv(h, 64, heads=1, concat=False, edge_dim=ed)
        elif gnn_type == "GAT":
            self.gnn1 = GATConv(h, h, heads=heads, concat=False)
            self.gnn2 = GATConv(h, 64, heads=1, concat=False)
        elif gnn_type == "GIN":
            self.gnn1 = GINConv(nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)),
                                train_eps=train_eps)
            self.gnn2 = GINConv(nn.Sequential(nn.Linear(h, 64), nn.SiLU(), nn.Linear(64, 64)),
                                train_eps=train_eps)
        elif gnn_type == "Transformer":
            self.gnn1 = TransformerConv(h, h, heads=heads, concat=False)
            self.gnn2 = TransformerConv(h, 64, heads=1, concat=False)
        elif gnn_type == "MPNN":
            self.gnn1 = NNConv(h, h, nn.Sequential(nn.Linear(1, 16), nn.SiLU(),
                                                   nn.Linear(16, h * h)), aggr=aggr)
            self.gnn2 = NNConv(h, 64, nn.Sequential(nn.Linear(1, 16), nn.SiLU(),
                                                    nn.Linear(16, h * 64)), aggr=aggr)
        else:
            raise ValueError(gnn_type)

    def node_embeddings(self, x, edge_index, edge_attr, batch):
        h = self.proj(x)
        if self.use_norm:
            h = self.norm(h, batch)
        if self.use_edge:                      # GATv2 (bond type in attention) and MPNN
            h = torch.relu(self.gnn1(h, edge_index, edge_attr))
            h = torch.relu(self.gnn2(h, edge_index, edge_attr))
        else:
            h = torch.relu(self.gnn1(h, edge_index))
            h = torch.relu(self.gnn2(h, edge_index))
        return h

    def forward(self, gb, x=None):
        x = gb.x if x is None else x
        h = self.node_embeddings(x, gb.edge_index, gb.edge_attr, gb.batch)
        pool = global_add_pool if self.pool == "sum" else global_mean_pool
        return pool(h, gb.batch, size=gb.num_graphs)


class PINNModel(nn.Module):
    """structure in {GAT, GIN, MPNN, Transformer, N_only, none}."""

    def __init__(self, structure="GATv2", pool="sum", use_norm=True, fusion="hadamard", enc=None):
        super().__init__()
        self.structure, self.fusion = structure, fusion
        if structure in GNN_ALL:
            kw = dict(DEFAULTS[structure])
            kw.update(enc or {})
            self.encoder = GraphEncoder(structure, pool, use_norm, **kw)
        elif structure == "N_only":
            self.n_embed = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 64))
        elif structure != "none":
            raise ValueError(structure)
        self.process_mlp = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 32),
                                         nn.SiLU(), nn.Linear(32, 64), nn.SiLU())
        if structure == "none":
            d_in = 64
        else:
            d_in = 192 if fusion == "hadamard" else 128
        self.regressor = nn.Sequential(nn.Linear(d_in, 64), nn.SiLU(),
                                       nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def structure_embeddings(self, gb, nval, x=None):
        if self.structure in GNN_ALL:
            return self.encoder(gb, x)
        if self.structure == "N_only":
            return self.n_embed(nval)
        return None

    def head(self, emb_per_sample, proc):
        p = self.process_mlp(proc)
        if self.structure == "none":
            f = p
        elif self.fusion == "hadamard":
            f = torch.cat([emb_per_sample, p, emb_per_sample * p], dim=-1)
        else:
            f = torch.cat([emb_per_sample, p], dim=-1)
        return self.regressor(f)

    def forward(self, gb, nval, gidx, proc, x=None):
        emb = self.structure_embeddings(gb, nval, x)
        e = emb[gidx] if emb is not None else None
        return self.head(e, proc)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# %% ------------------------------------------------------ physics penalties
def physics_terms(pred, proc, create_graph):
    """d(eta)/d(C, T, gamma) by reverse-mode autograd. Scaled inputs and the
    standardised target are monotone transforms of the raw quantities, so the
    sign of every derivative equals the sign in physical units."""
    g = torch.autograd.grad(pred, proc, grad_outputs=torch.ones_like(pred),
                            create_graph=create_graph, retain_graph=True)[0]
    dC, dT, dG = g[:, 0], g[:, 1], g[:, 2]
    L_T = torch.mean(torch.relu(dT) ** 2)          # enforce d(eta)/dT <= 0
    L_G = torch.mean(torch.relu(dG) ** 2)          # enforce d(eta)/dgamma <= 0
    L_C = torch.mean(torch.relu(-dC) ** 2)         # enforce d(eta)/dC >= 0
    return L_T, L_G, L_C, dC, dT, dG


VIOL_TOL = 1e-4   # same tolerance as the original notebook


# %% -------------------------------------------------------------- training
def evaluate(model, fd, gb, nval, gidx, proc_t, device):
    """Predictions in physical units plus derivative-sign violation rates."""
    model.eval()
    proc = proc_t.clone().to(device).requires_grad_(True)
    with torch.enable_grad():
        pred = model(gb.to(device), nval.to(device), gidx.to(device), proc)
        _, _, _, dC, dT, dG = physics_terms(pred, proc, create_graph=False)
    yhat = fd.y_inv(pred.detach().cpu().numpy()).ravel()
    viol = dict(viol_T=float((dT > VIOL_TOL).float().mean() * 100),
                viol_G=float((dG > VIOL_TOL).float().mean() * 100),
                viol_C=float((-dC > VIOL_TOL).float().mean() * 100))
    return yhat, viol


def train_model(model, fd, cfg, seed, lam=(0.1, 0.0, 0.0), device="cpu",
                history=False, trajectory=False):
    set_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    gtr = fd.train_batch.to(device)
    tr = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in fd.tr.items()}
    n = tr["proc"].shape[0]
    gen = torch.Generator().manual_seed(seed)
    hist, traj = [], []
    if trajectory:
        traj.append(torch.cat([p.detach().flatten().cpu() for p in model.parameters()]))
    t0 = time.perf_counter()
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot_loss = tot_mse = 0.0
        for s in range(0, n, cfg["batch_size"]):
            b = perm[s:s + cfg["batch_size"]].to(device)
            proc = tr["proc"][b].clone().requires_grad_(True)
            opt.zero_grad()
            pred = model(gtr, tr["nval"], tr["gidx"][b], proc)
            mse = F.mse_loss(pred, tr["y"][b])
            loss = mse
            if any(l > 0 for l in lam):
                L_T, L_G, L_C, *_ = physics_terms(pred, proc, create_graph=True)
                loss = mse + lam[0] * L_T + lam[1] * L_G + lam[2] * L_C
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(b)
            tot_mse += mse.item() * len(b)
        sched.step()
        if history:
            yhat, _ = evaluate(model, fd, fd.test_batch, fd.te["nval"], fd.te["gidx"],
                               fd.te["proc"], device)
            m = metrics(fd.te["y_raw"], yhat)
            hist.append(dict(epoch=ep, train_loss=tot_loss / n, train_mse=tot_mse / n,
                             test_R2=m["R2"], test_MAE=m["MAE"], test_RMSE=m["RMSE"]))
        if trajectory:
            traj.append(torch.cat([p.detach().flatten().cpu() for p in model.parameters()]))
    train_time = time.perf_counter() - t0
    yhat, viol = evaluate(model, fd, fd.test_batch, fd.te["nval"], fd.te["gidx"],
                          fd.te["proc"], device)
    out = dict(metrics=metrics(fd.te["y_raw"], yhat), viol=viol, yhat=yhat,
               train_time=train_time, history=hist)
    if trajectory:
        out["trajectory"] = torch.stack(traj)
    return out


# %% ------------------------------------------- extrapolation probe points
def probe_sets(cfg, polymers):
    """Fixed probe coordinates shared by every model (independent RNG)."""
    rng = np.random.default_rng(2026)
    sets = {}
    for p in polymers:
        k = cfg["extrap_points"]
        sets[p] = dict(
            ext_C=rng.uniform(5.0, cfg["extrap_C_max"], k),
            ext_T=rng.uniform(*cfg["T_range"], k),
            ext_G=rng.uniform(*cfg["G_range"], k),
        )
    sets["line_C"] = np.linspace(0.5, cfg["extrap_C_max"], 96)   # T=25 degC, gamma=10 1/s
    sets["surf_C"] = np.linspace(*cfg["C_range"], 30)
    sets["surf_T"] = np.linspace(*cfg["T_range"], 30)              # gamma = 50 1/s
    return sets


def probe_model(model, fd, probes, cfg, device):
    """Predictions on the extrapolation set, the C-line and the C-T surface for
    the held-out polymer of this fold."""
    p = fd.test_names[0]
    gb, nval = fd.test_batch, fd.te["nval"]
    S = fd.N_of[p] if fd.target == "eta_A" else None
    out = {}
    e = probes[p]
    proc = fd.proc_tensor(e["ext_C"], e["ext_T"], e["ext_G"])
    gidx = torch.zeros(len(e["ext_C"]), dtype=torch.long)
    yhat, viol = evaluate(model, fd, gb, nval, gidx, proc, device)
    out["ext_pred"], out["ext_viol"] = yhat, viol
    Cl = probes["line_C"]
    proc = fd.proc_tensor(Cl, np.full_like(Cl, 25.0), np.full_like(Cl, 10.0))
    out["line_pred"], _ = evaluate(model, fd, gb, nval, torch.zeros(len(Cl), dtype=torch.long),
                                   proc, device)
    CC, TT = np.meshgrid(probes["surf_C"], probes["surf_T"])
    proc = fd.proc_tensor(CC.ravel(), TT.ravel(), np.full(CC.size, 50.0))
    sp, sviol = evaluate(model, fd, gb, nval, torch.zeros(CC.size, dtype=torch.long), proc, device)
    out["surf_pred"], out["surf_viol"] = sp.reshape(CC.shape), sviol
    return out


# %% ---------------------------------------------- integrated gradients etc.
def attribution(model, fd, cfg, device):
    """Integrated gradients (zero baseline, joint straight-line path) for the six
    node features (summed over atoms) and the three process inputs, plus mean
    |d2 eta / d x_f d p_j| interaction strengths. GNN models only."""
    model.eval()
    gb = fd.test_batch.to(device)
    nval = fd.te["nval"].to(device)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(fd.te["y_raw"]), size=min(cfg["ig_samples"], len(fd.te["y_raw"])),
                     replace=False)
    p_full = fd.te["proc"][idx].to(device)
    x_full = gb.x.clone()
    n = len(idx)
    nat = x_full.shape[0]

    def emb_of(x):
        return model.encoder(gb, x)[0]           # (64,) for the single test graph

    gx = torch.zeros(n, nat, 6, device=device)
    gp = torch.zeros(n, 3, device=device)
    steps = cfg["ig_steps"]
    for s in range(1, steps + 1):
        a = s / steps
        xa = (a * x_full).detach()
        J = torch.autograd.functional.jacobian(emb_of, xa)          # (64, nat, 6)
        E = emb_of(xa).detach().unsqueeze(0).repeat(n, 1).requires_grad_(True)
        pa = (a * p_full).detach().requires_grad_(True)
        f = model.head(E, pa).sum()
        dE, dp = torch.autograd.grad(f, [E, pa])
        gx += torch.einsum("nk,kaf->naf", dE, J)
        gp += dp
    attr_x = (x_full.unsqueeze(0) * gx / steps).abs().sum(1)        # (n, 6)
    attr_p = (p_full * gp / steps).abs()                            # (n, 3)
    A = torch.cat([attr_x, attr_p], 1)
    share = (A / A.sum(1, keepdim=True).clamp_min(1e-12)).mean(0).cpu().numpy()

    # second-order structure x process interactions at the actual inputs
    J = torch.autograd.functional.jacobian(emb_of, x_full)            # (64, nat, 6)
    E = emb_of(x_full).detach().unsqueeze(0).repeat(n, 1).requires_grad_(True)
    pr = p_full.clone().requires_grad_(True)
    f = model.head(E, pr)
    g1 = torch.autograd.grad(f.sum(), pr, create_graph=True)[0]       # (n, 3)
    inter = np.zeros((6, 3))
    for j in range(3):
        dE = torch.autograd.grad(g1[:, j].sum(), E, retain_graph=True)[0]   # (n, 64)
        H = torch.einsum("nk,kaf->naf", dE, J).abs().sum(1)             # (n, 6)
        inter[:, j] = H.mean(0).detach().cpu().numpy()
    return share, inter


def node_embedding_table(model, graphs, polymer_order, device):
    model.eval()
    rows, embs = [], []
    with torch.no_grad():
        for p in polymer_order:
            g = Batch.from_data_list([graphs[p]]).to(device)
            h = model.encoder.node_embeddings(g.x, g.edge_index, g.edge_attr, g.batch)
            embs.append(h.cpu().numpy())
            for i in range(g.num_nodes):
                rows.append(dict(polymer=p, Z=int(g.x[i, 0].item())))
    return np.vstack(embs), pd.DataFrame(rows)


def loss_landscape(model, fd, traj, cfg, lam, device):
    """Li et al. (2018) style: PCA directions of the optimisation trajectory,
    training loss evaluated on a grid in that plane."""
    final = traj[-1]
    D = (traj - final).numpy()
    pca = PCA(n_components=2).fit(D)
    d1, d2 = (torch.tensor(pca.components_[i], dtype=torch.float) for i in range(2))
    coords = D @ pca.components_.T
    pad = 0.25
    a_lo, a_hi = coords[:, 0].min(), coords[:, 0].max()
    b_lo, b_hi = coords[:, 1].min(), coords[:, 1].max()
    ra, rb = (a_hi - a_lo) or 1.0, (b_hi - b_lo) or 1.0
    A = np.linspace(a_lo - pad * ra, a_hi + pad * ra, cfg["landscape_grid"])
    B = np.linspace(b_lo - pad * rb, b_hi + pad * rb, cfg["landscape_grid"])
    rng = np.random.default_rng(0)
    sub = torch.tensor(rng.choice(fd.tr["proc"].shape[0], cfg["landscape_subset"],
                                  replace=False))
    gtr = fd.train_batch.to(device)
    probe = copy.deepcopy(model).to(device)
    shapes = [p.shape for p in probe.parameters()]
    sizes = [p.numel() for p in probe.parameters()]

    def load(vec):
        for p, chunk in zip(probe.parameters(), torch.split(vec, sizes)):
            p.data.copy_(chunk.view_as(p).to(device))

    Z = np.zeros((len(B), len(A)))
    for i, b in enumerate(B):
        for j, a in enumerate(A):
            load(final + a * d1 + b * d2)
            proc = fd.tr["proc"][sub].to(device).requires_grad_(True)
            pred = probe(gtr, fd.tr["nval"].to(device), fd.tr["gidx"][sub].to(device), proc)
            mse = F.mse_loss(pred, fd.tr["y"][sub].to(device))
            L_T, L_G, L_C, *_ = physics_terms(pred, proc, create_graph=False)
            Z[i, j] = float(mse + lam[0] * L_T + lam[1] * L_G + lam[2] * L_C)
    return dict(A=A, B=B, Z=Z, path=coords, var=pca.explained_variance_ratio_)


def inference_latency(model, fd, reps, device):
    model.eval()
    gb = fd.test_batch.to(device)
    nval = fd.te["nval"].to(device)
    gidx = fd.te["gidx"][:1].to(device)
    proc = fd.te["proc"][:1].to(device)
    with torch.no_grad():
        for _ in range(20):
            model(gb, nval, gidx, proc)
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            model(gb, nval, gidx, proc)
        if device != "cpu":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000.0


# %% ---------------------------------------------------- tabular baselines
def tabular_features(df, graphs):
    pooled = {p: g.x.sum(0).numpy() for p, g in graphs.items()}     # 6-D sum pooling
    X = np.column_stack([np.vstack([pooled[p] for p in df["polymer"]]),
                         df[["C", "T", "gamma"]].values])           # 9-D
    return X


def tabular_model(name, seed):
    if name == "RF":
        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)
    if name == "SVR":
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.05, gamma="scale")),
            transformer=StandardScaler())
    if name == "MLP":
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(),
                                    MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000,
                                                 learning_rate_init=1e-3, random_state=seed)),
            transformer=StandardScaler())
    raise ValueError(name)


# %% ------------------------------------------------------------ experiments
class Runner:
    def __init__(self, cfg, out, log):
        self.cfg, self.out, self.log = cfg, out, log
        want = cfg.get("device", "auto")
        if want == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if want == "auto" else want
        self.rows = []
        self.store = defaultdict(dict)   # predictions, histories, probes
        self.df, self.graphs, self.attrs = build_dataset(cfg)
        self.polymers = list(self.graphs.keys())
        self.folds = make_folds(self.df)
        self.probes = probe_sets(cfg, self.polymers)
        self.fd_cache = {}

        # Resume from existing results if available
        rdir = os.path.join(self.out, "results")
        csv_path = os.path.join(rdir, "runs.csv")
        store_path = os.path.join(rdir, "store.pt")
        if os.path.isfile(csv_path) and os.path.isfile(store_path):
            try:
                prev_df = pd.read_csv(csv_path)
                self.rows = prev_df.to_dict("records")
                prev_store = torch.load(store_path, map_location="cpu", weights_only=False)
                for k, v in prev_store.items():
                    if isinstance(v, dict):
                        self.store[k].update(v)
                    else:
                        self.store[k] = v
                self.log(f"[RESUME] Loaded {len(self.rows)} existing runs and {len(self.store)} store collections from {rdir}")
            except Exception as e:
                self.log(f"[RESUME WARNING] Could not load checkpoint ({e}); starting fresh")
        if not self.rows and cfg.get("previous_results"):
            self.import_previous(cfg["previous_results"])

        # model selection state (Table S2)
        os.makedirs(rdir, exist_ok=True)  # needed on a fresh run without --previous-results
        self.sel_path = os.path.join(rdir, "selection.csv")
        self.sel = pd.read_csv(self.sel_path).to_dict("records") if os.path.isfile(self.sel_path) else []
        if cfg.get("gatv2_selection") and not any(r["encoder"] == PROPOSED for r in self.sel):
            self.import_gatv2_selection(cfg["gatv2_selection"])
        self.choice = {}

    # ------------------------------------------------- reuse of previous results
    # (experiment, model) pairs whose code path does not involve the graph encoder
    REUSE = [("E2_tabular", None), ("E3_controls", "N-only"), ("E3_controls", "Process-only"),
             ("E3_targetB", "N-only")]

    def import_previous(self, prev_dir):
        """Copy encoder-independent rows (and their stored predictions/histories) from the
        previous full run; previous fixed-setting GNN rows become experiment 'E1_default'."""
        csv_path = os.path.join(prev_dir, "runs.csv")
        store_path = os.path.join(prev_dir, "store.pt")
        if not (os.path.isfile(csv_path) and os.path.isfile(store_path)):
            raise FileNotFoundError(f"--previous-results: runs.csv/store.pt not found in {prev_dir}")
        prev = pd.read_csv(csv_path)
        pst = torch.load(store_path, map_location="cpu", weights_only=False)
        keep = np.zeros(len(prev), bool)
        for exp, model in self.REUSE:
            keep |= (prev.experiment == exp).values & ((prev.model == model).values if model else True)
        reuse = prev[keep].copy()
        default = prev[(prev.experiment == "E1_main")].copy()
        rename = {m: (m + " (default settings)") for m in default.model.unique()}
        rename["PINN-GAT"] = "PINN-GAT (previous model, GATv1)"
        default["model"] = default.model.map(rename)
        default["experiment"] = "E1_default"
        n = 0
        for _, r in reuse.iterrows():
            tag = (r.experiment, r.model, r.target, int(r.seed), int(r.fold))
            for coll in ("pred", "hist"):
                if tag in pst.get(coll, {}):
                    self.store[coll][tag] = pst[coll][tag]
            n += 1
        for (_, r), (_, r0) in zip(default.iterrows(), prev[prev.experiment == "E1_main"].iterrows()):
            old = (r0.experiment, r0.model, r0.target, int(r0.seed), int(r0.fold))
            new = (r.experiment, r.model, r.target, int(r.seed), int(r.fold))
            for coll in ("pred", "hist"):
                if old in pst.get(coll, {}):
                    self.store[coll][new] = pst[coll][old]
        self.rows = pd.concat([reuse, default]).to_dict("records")
        self.save_results()
        man = dict(source=os.path.abspath(prev_dir), reused_rows=int(n), default_rows=int(len(default)),
                   reused=sorted({f"{a} / {b}" for a, b in zip(reuse.experiment, reuse.model)}))
        with open(os.path.join(self.out, "results", "reuse_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(man, f, indent=1, ensure_ascii=False)
        self.log(f"[REUSE] {n} encoder-independent rows and {len(default)} previous fixed-setting "
                 f"GNN rows imported from {prev_dir}")

    def import_gatv2_selection(self, path):
        """Selection already run by pinn_gatv2_experiment.py (identical procedure)."""
        s = pd.read_csv(path)
        for _, r in s.iterrows():
            self.sel.append(dict(encoder=PROPOSED, outer_fold=int(r.outer_fold), val_family=r.val_family,
                                 config=json.dumps(dict(hidden=int(r.hidden), heads=int(r.heads))),
                                 val_R2=r.val_R2, val_MAE=r.val_MAE, val_RMSE=r.val_RMSE))
        os.makedirs(os.path.dirname(self.sel_path), exist_ok=True)
        pd.DataFrame(self.sel).to_csv(self.sel_path, index=False)
        self.log(f"[SELECT] {len(s)} GATv2 selection runs imported from {path}")

    # ---------------------------------------------------------- model selection
    def inner_fold(self, fold):
        """Hold out one TRAINING family for validation (rotates with the outer fold)."""
        fams = sorted(fold["train_polymers"])
        val = fams[(fold["k"] - 1) % len(fams)]
        pol = self.df["polymer"].values
        tr = np.array([i for i in fold["train_idx"] if pol[i] != val])
        va = np.array([i for i in fold["train_idx"] if pol[i] == val])
        return dict(k=100 + fold["k"], train_idx=tr, test_idx=va, test_polymer=val,
                    train_polymers=sorted(set(fams) - {val}))

    def exp_select(self):
        """E0: per outer fold, choose each encoder's setting on an inner validation family
        (seed = first seed, lambda_T = 0.1, same recipe). The test family is never used."""
        lam = (self.cfg["lambda_T"], 0.0, 0.0)
        seed = self.cfg["seeds"][0]
        for gt in GNN_TYPES:
            if gt not in self.cfg["tune"]:
                continue
            for fold in self.folds:
                inner = self.inner_fold(fold)
                fd = self.fd(inner)
                for g in GRIDS[gt]:
                    cj = json.dumps(g)
                    if any(r["encoder"] == gt and int(r["outer_fold"]) == fold["k"] and
                           json.loads(r["config"]) == g for r in self.sel):
                        continue
                    res = train_model(PINNModel(gt, enc=g), fd, self.cfg, seed, lam, self.device)
                    m = res["metrics"]
                    self.sel.append(dict(encoder=gt, outer_fold=fold["k"], val_family=inner["test_polymer"],
                                         config=cj, val_R2=m["R2"], val_MAE=m["MAE"], val_RMSE=m["RMSE"]))
                    pd.DataFrame(self.sel).to_csv(self.sel_path, index=False)
                    self.log(f"[E0] {gt:11s} outer {fold['k']} val={inner['test_polymer']:17s} {cj} "
                             f"val RMSE={m['RMSE']:.2f} t={res['train_time']:.1f}s")
        S = pd.DataFrame(self.sel)
        for gt in GNN_TYPES:
            for fold in self.folds:
                if gt in self.cfg["tune"]:
                    s = S[(S.encoder == gt) & (S.outer_fold == fold["k"])].sort_values("val_RMSE")
                    self.choice[(gt, fold["k"])] = json.loads(s.iloc[0]["config"])
                else:
                    self.choice[(gt, fold["k"])] = dict(DEFAULTS[gt])
        self.log("[E0] chosen settings: " + json.dumps(
            {f"{g} fold {k}": v for (g, k), v in self.choice.items()}))

    def enc_for(self, structure, fold):
        if structure not in GNN_TYPES:
            return dict(DEFAULTS.get(structure, {}))
        if not self.choice:
            self.exp_select()
        return dict(self.choice[(structure, fold["k"])])

    def is_run_completed(self, exp, name, target, seed, fold_k, probes=False, history=False, attrib=False):
        found = any(
            str(r.get("experiment")) == str(exp) and
            str(r.get("model")) == str(name) and
            str(r.get("target")) == str(target) and
            int(r.get("seed")) == int(seed) and
            int(r.get("fold")) == int(fold_k)
            for r in self.rows
        )
        if not found:
            return False
        tag = (exp, name, target, seed, fold_k)
        if "pred" not in self.store or tag not in self.store["pred"]:
            return False
        if history and ("hist" not in self.store or tag not in self.store["hist"]):
            return False
        if probes and ("probe" not in self.store or tag not in self.store["probe"]):
            return False
        if attrib and ("attr" not in self.store or tag not in self.store["attr"]):
            return False
        return True

    # ----------------------------------------------------------------- helpers
    def fd(self, fold, target="eta_A", scale_target=True, graph_override=None, key=None):
        k = (fold["k"], target, scale_target, key)
        if k not in self.fd_cache:
            self.fd_cache[k] = FoldData(self.df, fold, self.graphs, self.polymers, target,
                                        scale_target, graph_override)
        return self.fd_cache[k]

    def record(self, exp, model_name, seed, fold, res, target="eta_A", extra=None):
        row = dict(experiment=exp, model=model_name, target=target, seed=seed,
                   fold=fold["k"], test_polymer=fold["test_polymer"], **res["metrics"])
        row.update(res.get("viol", {}))
        row["train_time_s"] = res.get("train_time", np.nan)
        if extra:
            row.update(extra)
        self.rows.append(row)

    def gnn_run(self, exp, name, structure, seed, fold, lam, target="eta_A", pool="sum",
                use_norm=True, fusion="hadamard", scale_target=True, history=False,
                probes=False, graph_override=None, key=None, trajectory=False, attrib=False,
                enc_update=None):
        fd = self.fd(fold, target, scale_target, graph_override, key)
        enc = self.enc_for(structure, fold) if structure in GNN_ALL else None
        if enc is not None and enc_update:
            enc.update(enc_update)
        set_seed(seed)
        model = PINNModel(structure, pool, use_norm, fusion, enc=enc)
        res = train_model(model, fd, self.cfg, seed, lam, self.device, history, trajectory)
        extra = dict(lambda_T=lam[0], lambda_G=lam[1], lambda_C=lam[2], params=n_params(model),
                     encoder_setting=json.dumps(enc) if enc is not None else "")
        tag = (exp, name, target, seed, fold["k"])
        self.store["pred"][tag] = res["yhat"]
        if history:
            self.store["hist"][tag] = res["history"]
        if probes:
            pr = probe_model(model, fd, self.probes, self.cfg, self.device)
            self.store["probe"][tag] = pr
            extra.update({f"ext_{k}": v for k, v in pr["ext_viol"].items()})
            extra.update({f"surf_{k}": v for k, v in pr["surf_viol"].items()})
            truth = self.extrap_truth(fold["test_polymer"])
            extra.update({f"ext_{k}": v for k, v in metrics(truth, pr["ext_pred"]).items()})
        if exp == "E1_main":
            cdir = os.path.join(self.out, "results", "checkpoints")
            os.makedirs(cdir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(cdir, f"{name}_seed{seed}_fold{fold['k']}.pt"))
        if attrib and structure in GNN_ALL:
            share, inter = attribution(model, fd, self.cfg, self.device)
            self.store["attr"][tag] = (share, inter)
        self.record(exp, name, seed, fold, res, target, extra)
        return model, res, fd

    def extrap_truth(self, polymer):
        e = self.probes[polymer]
        N = int(self.df[self.df.polymer == polymer]["N"].iloc[0])
        return target_equation(N, e["ext_C"], e["ext_T"], e["ext_G"], self.cfg["beta"])

    # ------------------------------------------------------------- experiments
    def exp_main(self):
        """E1: four GNN encoders, lambda_T = 0.1, all folds x seeds. An encoder that is not
        tuned (--tune) keeps its default setting, so its previous E1 runs are reused as is."""
        lam = (self.cfg["lambda_T"], 0.0, 0.0)
        for gt in GNN_TYPES:
            if gt != PROPOSED and gt not in self.cfg["tune"]:
                src = f"PINN-{gt} (default settings)"
                have = {(int(r["seed"]), int(r["fold"])) for r in self.rows
                        if r["experiment"] == "E1_main" and r["model"] == f"PINN-{gt}"}
                for r in [r for r in self.rows if r["experiment"] == "E1_default" and r["model"] == src]:
                    if (int(r["seed"]), int(r["fold"])) in have:
                        continue
                    r2 = dict(r, experiment="E1_main", model=f"PINN-{gt}")
                    self.rows.append(r2)
                    for coll in ("pred", "hist"):
                        old = ("E1_default", src, r["target"], int(r["seed"]), int(r["fold"]))
                        if old in self.store[coll]:
                            self.store[coll][("E1_main", f"PINN-{gt}", r["target"], int(r["seed"]),
                                              int(r["fold"]))] = self.store[coll][old]
                self.log(f"[E1] PINN-{gt}: not tuned, previous default-setting runs reused")
        all_done = True
        for gt in GNN_TYPES:
            for seed in self.cfg["seeds"]:
                for fold in self.folds:
                    is_gat = gt == PROPOSED
                    if not self.is_run_completed("E1_main", f"PINN-{gt}", "eta_A", seed, fold["k"],
                                                 probes=is_gat, history=True, attrib=is_gat):
                        all_done = False
                        break
        if all_done and "landscape" in self.store and "node_emb" in self.store and "latency" in self.store:
            self.log("[E1_main] All runs already completed. Skipping.")
            return

        for gt in GNN_TYPES:
            for seed in self.cfg["seeds"]:
                for fold in self.folds:
                    is_gat = gt == PROPOSED
                    if self.is_run_completed("E1_main", f"PINN-{gt}", "eta_A", seed, fold["k"],
                                             probes=is_gat, history=True, attrib=is_gat):
                        continue
                    model, res, fd = self.gnn_run(
                        "E1_main", f"PINN-{gt}", gt, seed, fold, lam, history=True,
                        probes=is_gat, attrib=is_gat,
                        trajectory=(is_gat and seed == self.cfg["seeds"][0] and fold["k"] == 1))
                    m = res["metrics"]
                    self.log(f"[E1] PINN-{gt:11s} seed {seed} fold {fold['k']} "
                             f"({fold['test_polymer']:17s}) R2={m['R2']:.4f} "
                             f"MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} "
                             f"t={res['train_time']:.1f}s")
                    if is_gat and seed == self.cfg["seeds"][0]:
                        if fold["k"] == 1:
                            self.store["landscape"] = loss_landscape(
                                model, fd, res["trajectory"], self.cfg, lam, self.device)
                            emb, meta = node_embedding_table(model, self.graphs,
                                                             self.polymers, self.device)
                            self.store["node_emb"] = (emb, meta)
                        lat = inference_latency(model, fd, self.cfg["latency_reps"], self.device)
                        self.store["latency"][fold["k"]] = lat
                    if seed == self.cfg["seeds"][0] and fold["k"] == 1:
                        self.store["params"][f"PINN-{gt}"] = n_params(model)
                        self.store["latency_model"][f"PINN-{gt}"] = inference_latency(
                            model, fd, self.cfg["latency_reps"], self.device)
                    self.save_results()

    def exp_default(self):
        """E1_default: fixed-setting graph encoders (hidden 32; 2 heads, fixed epsilon or mean
        aggregation), lambda_T = 0.1, all folds x seeds. PINN-GAT (original GAT layers, no bond
        order) is reported in the paper from these runs. Rows imported with --previous-results
        are skipped."""
        lam = (self.cfg["lambda_T"], 0.0, 0.0)
        names = {"GAT": "PINN-GAT (previous model, GATv1)", "GIN": "PINN-GIN (default settings)",
                 "MPNN": "PINN-MPNN (default settings)",
                 "Transformer": "PINN-Transformer (default settings)"}
        for gt, name in names.items():
            for seed in self.cfg["seeds"]:
                for fold in self.folds:
                    if self.is_run_completed("E1_default", name, "eta_A", seed, fold["k"]):
                        continue
                    _, res, _ = self.gnn_run("E1_default", name, gt, seed, fold, lam, history=True,
                                             enc_update=dict(DEFAULTS[gt]))
                    m = res["metrics"]
                    self.log(f"[E1_default] {name:36s} seed {seed} fold {fold['k']} "
                             f"R2={m['R2']:.4f} MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f}")

    def exp_tabular(self):
        """E2: RF, SVR, MLP on 6 sum-pooled atom descriptors + C, T, gamma."""
        all_done = True
        for target in ["eta_A", "eta_B"]:
            for name in ["RF", "SVR", "MLP"]:
                seeds = [self.cfg["seeds"][0]] if name == "SVR" else self.cfg["seeds"]
                for seed in seeds:
                    for fold in self.folds:
                        if not any(str(r.get("experiment")) == "E2_tabular" and str(r.get("model")) == name and
                                   str(r.get("target")) == target and int(r.get("seed")) == int(seed) and
                                   int(r.get("fold")) == int(fold["k"]) for r in self.rows):
                            all_done = False
                            break
        if all_done:
            self.log("[E2_tabular] All runs already completed. Skipping.")
            return

        for target in ["eta_A", "eta_B"]:
            X = tabular_features(self.df, self.graphs)
            y = self.df[target].values
            for name in ["RF", "SVR", "MLP"]:
                seeds = [self.cfg["seeds"][0]] if name == "SVR" else self.cfg["seeds"]
                for seed in seeds:
                    for fold in self.folds:
                        if any(str(r.get("experiment")) == "E2_tabular" and str(r.get("model")) == name and
                               str(r.get("target")) == target and int(r.get("seed")) == int(seed) and
                               int(r.get("fold")) == int(fold["k"]) for r in self.rows):
                            continue
                        m = tabular_model(name, seed)
                        t0 = time.perf_counter()
                        m.fit(X[fold["train_idx"]], y[fold["train_idx"]])
                        tt = time.perf_counter() - t0
                        yhat = m.predict(X[fold["test_idx"]])
                        res = dict(metrics=metrics(y[fold["test_idx"]], yhat), train_time=tt)
                        self.store["pred"][("E2_tabular", name, target, seed, fold["k"])] = yhat
                        self.record("E2_tabular", name, seed, fold, res, target)
                        # SVR is deterministic: replicate its row for every seed
                        if name == "SVR":
                            for s2 in self.cfg["seeds"][1:]:
                                self.record("E2_tabular", name, s2, fold, res, target)
                        self.save_results()
                self.log(f"[E2] {name} target {target} done")

    def exp_controls(self):
        """E3: atom-count-only, process-only, shuffled topology; target B."""
        all_done = True
        for seed in self.cfg["seeds"]:
            for fold in self.folds:
                for name in ["N-only", "Process-only", "PINN-GATv2 (shuffled topology)"]:
                    if not self.is_run_completed("E3_controls", name, "eta_A", seed, fold["k"],
                                                 history=(name != "PINN-GATv2 (shuffled topology)")):
                        all_done = False
                        break
                for name in ["PINN-GATv2", "PINN-GIN", "N-only"]:
                    if not self.is_run_completed("E3_targetB", name, "eta_B", seed, fold["k"]):
                        all_done = False
                        break
        if all_done:
            self.log("[E3_controls] All runs already completed. Skipping.")
            return

        lam = (self.cfg["lambda_T"], 0.0, 0.0)
        for seed in self.cfg["seeds"]:
            rng = np.random.default_rng(seed)
            shuffled = {p: shuffle_topology(g, rng) for p, g in self.graphs.items()}
            for fold in self.folds:
                for name, struct, kw in [
                    ("N-only", "N_only", {}),
                    ("Process-only", "none", {}),
                    ("PINN-GATv2 (shuffled topology)", PROPOSED,
                     dict(graph_override=shuffled, key=f"shuf{seed}")),
                ]:
                    if self.is_run_completed("E3_controls", name, "eta_A", seed, fold["k"],
                                             history=(name != "PINN-GATv2 (shuffled topology)")):
                        continue
                    _, res, _ = self.gnn_run("E3_controls", name, struct, seed, fold, lam,
                                             history=(name != "PINN-GATv2 (shuffled topology)"),
                                             **kw)
                    self.log(f"[E3] {name:28s} seed {seed} fold {fold['k']} "
                             f"R2={res['metrics']['R2']:.4f}")
                    self.save_results()
                for name, struct in [("PINN-GATv2", PROPOSED), ("PINN-GIN", "GIN"),
                                     ("N-only", "N_only")]:
                    if self.is_run_completed("E3_targetB", name, "eta_B", seed, fold["k"]):
                        continue
                    _, res, _ = self.gnn_run("E3_targetB", name, struct, seed, fold, lam,
                                             target="eta_B")
                    self.log(f"[E3-B] {name:10s} seed {seed} fold {fold['k']} "
                             f"R2={res['metrics']['R2']:.4f}")
                    self.save_results()

    def exp_ablation(self):
        """E4: ablation ladder under the identical protocol (GATv2 with the per-fold selected
        setting, lambda_T=0.1). Config D (full model) is the E1 PINN-GATv2 run; rung E removes
        the bond-type edge features from D."""
        lam = (self.cfg["lambda_T"], 0.0, 0.0)
        ladder = [("A: mean pool, concat, no GraphNorm, raw target",
                   dict(pool="mean", use_norm=False, fusion="concat", scale_target=False)),
                  ("B: A + standardised target",
                   dict(pool="mean", use_norm=False, fusion="concat", scale_target=True)),
                  ("C: B + GraphNorm + Hadamard fusion",
                   dict(pool="mean", use_norm=True, fusion="hadamard", scale_target=True)),
                  ("E: D without bond-type edge features",
                   dict(pool="sum", use_norm=True, fusion="hadamard", scale_target=True,
                        enc_update={"use_edge": False}))]
        all_done = True
        for name, kw in ladder:
            for seed in self.cfg["sweep_seeds"]:
                for fold in self.folds:
                    if not self.is_run_completed("E4_ablation", name, "eta_A", seed, fold["k"], history=True):
                        all_done = False
                        break
        if all_done:
            self.log("[E4_ablation] All runs already completed. Skipping.")
            return

        for name, kw in ladder:
            for seed in self.cfg["sweep_seeds"]:
                for fold in self.folds:
                    if self.is_run_completed("E4_ablation", name, "eta_A", seed, fold["k"], history=True):
                        continue
                    _, res, _ = self.gnn_run("E4_ablation", name, PROPOSED, seed, fold, lam,
                                             history=True, **kw)
                    self.log(f"[E4] {name[:2]} seed {seed} fold {fold['k']} "
                             f"R2={res['metrics']['R2']:.4f}")
                    self.save_results()

    def exp_penalties(self):
        """E5: physics penalty combinations (GATv2). (0.1,0,0) is reused from E1."""
        combos = {"None (λ=0)": (0.0, 0.0, 0.0),
                  "Shear only": (0.0, 0.1, 0.0),
                  "Concentration only": (0.0, 0.0, 0.1),
                  "All three": (0.1, 0.1, 0.1)}
        for name, lam in combos.items():
            for seed in self.cfg["seeds"]:
                for fold in self.folds:
                    if self.is_run_completed("E5_penalties", name, "eta_A", seed, fold["k"], probes=True):
                        continue
                    _, res, _ = self.gnn_run("E5_penalties", name, PROPOSED, seed, fold, lam,
                                             probes=True)
                    self.log(f"[E5] {name:18s} seed {seed} fold {fold['k']} "
                             f"R2={res['metrics']['R2']:.4f} vT={res['viol']['viol_T']:.1f}%")
                    self.save_results()

    def exp_sweep(self):
        """E6: lambda_T sweep on all five folds (0 and 0.1 reused from E5/E1)."""
        for lt in self.cfg["lambda_sweep"]:
            if lt in (0.0, self.cfg["lambda_T"]):
                continue
            for seed in self.cfg["sweep_seeds"]:
                for fold in self.folds:
                    if self.is_run_completed("E6_sweep", f"λT={lt}", "eta_A", seed, fold["k"], probes=True):
                        continue
                    _, res, _ = self.gnn_run("E6_sweep", f"λT={lt}", PROPOSED, seed, fold,
                                             (lt, 0.0, 0.0), probes=True)
                    self.log(f"[E6] λT={lt} seed {seed} fold {fold['k']} "
                             f"R2={res['metrics']['R2']:.4f}")
                    self.save_results()

    def run_all(self):
        t0 = time.perf_counter()
        for f in [self.exp_select, self.exp_main, self.exp_default, self.exp_tabular, self.exp_controls, self.exp_ablation,
                  self.exp_penalties, self.exp_sweep]:
            ts = time.perf_counter()
            f()
            self.log(f"== {f.__name__} finished in {(time.perf_counter() - ts) / 60:.1f} min")
            self.save_results()
        self.log(f"== all experiments finished in {(time.perf_counter() - t0) / 60:.1f} min")

    def save_results(self):
        rdir = os.path.join(self.out, "results")
        os.makedirs(rdir, exist_ok=True)
        csv_tmp = os.path.join(rdir, "runs.tmp.csv")
        csv_path = os.path.join(rdir, "runs.csv")
        store_tmp = os.path.join(rdir, "store.tmp.pt")
        store_path = os.path.join(rdir, "store.pt")
        pd.DataFrame(self.rows).to_csv(csv_tmp, index=False)
        torch.save(dict(self.store), store_tmp)
        if os.path.exists(csv_path):
            os.replace(csv_tmp, csv_path)
        else:
            os.rename(csv_tmp, csv_path)
        if os.path.exists(store_path):
            os.replace(store_tmp, store_path)
        else:
            os.rename(store_tmp, store_path)


# %% ------------------------------------------------------------------ tables
def mean_sd(series, digits=4):
    s = pd.Series(series).dropna()
    if len(s) == 0:
        return "–"
    if len(s) == 1:
        return f"{s.iloc[0]:.{digits}f}"
    return f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}"


def summarise(runs, sel):
    """Per seed: average over the five folds. Reported: mean over seeds of the
    fold-average ± SD over seeds, and the SD across folds (seed-averaged)."""
    sub = runs[sel]
    per_seed = sub.groupby("seed")[["R2", "MAE", "RMSE"]].mean()
    per_fold = sub.groupby("fold")[["R2", "MAE", "RMSE"]].mean()
    d = {}
    for m, dg in [("R2", 4), ("MAE", 2), ("RMSE", 2)]:
        d[m] = mean_sd(per_seed[m], dg)
        d[f"{m} SD across folds"] = f"{per_fold[m].std(ddof=1):.{dg}f}" if len(per_fold) > 1 else "–"
    d["n runs"] = len(sub)
    return d


def build_tables(runs, R, cfg):
    T = {}
    # Table 1 ----------------------------------------------------------------
    t1 = R.attrs.copy()
    T["Table1_graph_attributes"] = t1

    # Table 2: benchmark (target A) -----------------------------------------
    ours = (runs.experiment == "E1_main") & (runs.model == f"PINN-{PROPOSED}")
    rows = []
    for name in ["MLP", "SVR", "RF"]:
        sel = (runs.experiment == "E2_tabular") & (runs.model == name) & (runs.target == "eta_A")
        rows.append({"Model": name, "Input": "9-D sum-pooled descriptors + C, T, γ",
                     **summarise(runs, sel), **paired_p(runs, ours, sel), "Mean parameters": "–"})
    for gt in GNN_TYPES:
        sel = (runs.experiment == "E1_main") & (runs.model == f"PINN-{gt}")
        rows.append({"Model": f"PINN-{gt}", "Input": "2D molecular graph + C, T, γ",
                     **summarise(runs, sel), **paired_p(runs, ours, sel),
                     "Mean parameters": int(round(runs[sel]["params"].mean())) if sel.any() else "–"})
    T["Table2_benchmark"] = pd.DataFrame(rows)

    # Table 3: ablation ladder -----------------------------------------------
    rows = []
    sw = runs.seed.isin(cfg["sweep_seeds"])
    d_sel = ours & sw
    abl = sorted(runs[runs.experiment == "E4_ablation"].model.unique())
    items = [(n, (runs.experiment == "E4_ablation") & (runs.model == n) & sw) for n in abl if n[0] < "D"]
    items.append(("D: C + global sum pooling (full PINN-GATv2)", d_sel))
    items += [(n, (runs.experiment == "E4_ablation") & (runs.model == n) & sw) for n in abl if n[0] > "D"]
    items.append(("D with the previous GATv1 encoder (previous PINN-GAT)",
                  (runs.experiment == "E1_default") & (runs.model == "PINN-GAT (previous model, GATv1)") & sw))
    for name, sel in items:
        if not sel.any():
            continue
        pp = paired_p(runs, d_sel, sel)
        if name.startswith("D:"):
            pp = {k: "–" for k in pp}
        rows.append({"Configuration": name, **summarise(runs, sel), **pp})
    T["Table3_ablation"] = pd.DataFrame(rows)

    # Table 4: lambda_T sweep (all folds) ------------------------------------
    gat = runs[(runs.model == "PINN-GATv2") & (runs.experiment == "E1_main")]
    rows = []
    for lt in cfg["lambda_sweep"]:
        if lt == 0.0:
            sel = (runs.experiment == "E5_penalties") & (runs.model == "None (λ=0)")
        elif np.isclose(lt, cfg["lambda_T"]):
            sel = (runs.experiment == "E1_main") & (runs.model == "PINN-GATv2")
        else:
            sel = (runs.experiment == "E6_sweep") & (runs.model == f"λT={lt}")
        sub = runs[sel & runs.seed.isin(cfg["sweep_seeds"])]
        if len(sub) == 0:
            continue
        d = summarise(runs, sel & runs.seed.isin(cfg["sweep_seeds"]))
        rows.append({"λT": lt, "R2": d["R2"], "MAE (cP)": d["MAE"], "RMSE (cP)": d["RMSE"],
                     "Thermal violations, test (%)": mean_sd(sub["viol_T"], 2),
                     "Thermal violations, C>5 wt% (%)": mean_sd(sub["ext_viol_T"], 2),
                     "MAE C>5 wt% (cP)": mean_sd(sub["ext_MAE"], 1),
                     "n runs": len(sub)})
    T["Table4_lambda_sweep"] = pd.DataFrame(rows)

    # Table 5: penalty combinations ------------------------------------------
    combos = [("None (λ=0)", (runs.experiment == "E5_penalties") & (runs.model == "None (λ=0)")),
              ("Thermal only (λT=0.1, baseline)", (runs.experiment == "E1_main") & (runs.model == "PINN-GATv2")),
              ("Shear only (λγ=0.1)", (runs.experiment == "E5_penalties") & (runs.model == "Shear only")),
              ("Concentration only (λC=0.1)", (runs.experiment == "E5_penalties") & (runs.model == "Concentration only")),
              ("All three (0.1 each)", (runs.experiment == "E5_penalties") & (runs.model == "All three"))]
    rows = []
    for name, sel in combos:
        sub = runs[sel]
        if len(sub) == 0:
            continue
        d = summarise(runs, sel)
        rows.append({"Active penalties": name, "R2": d["R2"], "MAE (cP)": d["MAE"],
                     "RMSE (cP)": d["RMSE"],
                     "∂η/∂T>0 test (%)": mean_sd(sub["viol_T"], 2),
                     "∂η/∂γ>0 test (%)": mean_sd(sub["viol_G"], 2),
                     "∂η/∂C<0 test (%)": mean_sd(sub["viol_C"], 2),
                     "∂η/∂T>0 C>5 (%)": mean_sd(sub["ext_viol_T"], 2),
                     "∂η/∂γ>0 C>5 (%)": mean_sd(sub["ext_viol_G"], 2),
                     "∂η/∂C<0 C>5 (%)": mean_sd(sub["ext_viol_C"], 2),
                     "MAE C>5 wt% (cP)": mean_sd(sub["ext_MAE"], 1)})
    T["Table5_penalties"] = pd.DataFrame(rows)

    # Table 6: controls and structure-dependent target -----------------------
    rows = []
    ref = gat.set_index(["seed", "fold"])["RMSE"]
    for target, items in [
        ("A (S = N)", [("PINN-GATv2", (runs.experiment == "E1_main") & (runs.model == "PINN-GATv2")),
                       ("PINN-GIN", (runs.experiment == "E1_main") & (runs.model == "PINN-GIN")),
                       ("PINN-GATv2 (shuffled topology)", (runs.experiment == "E3_controls") & (runs.model == "PINN-GATv2 (shuffled topology)")),
                       ("N-only (atom count + C, T, γ)", (runs.experiment == "E3_controls") & (runs.model == "N-only")),
                       ("Process-only (C, T, γ)", (runs.experiment == "E3_controls") & (runs.model == "Process-only")),
                       ("RF (tabular)", (runs.experiment == "E2_tabular") & (runs.model == "RF") & (runs.target == "eta_A"))]),
        ("B (S = 2 × ring atoms)", [("PINN-GATv2", (runs.experiment == "E3_targetB") & (runs.model == "PINN-GATv2")),
                                    ("PINN-GIN", (runs.experiment == "E3_targetB") & (runs.model == "PINN-GIN")),
                                    ("N-only (atom count + C, T, γ)", (runs.experiment == "E3_targetB") & (runs.model == "N-only")),
                                    ("RF (tabular)", (runs.experiment == "E2_tabular") & (runs.model == "RF") & (runs.target == "eta_B"))])]:
        refsel = items[0][1]
        refr = runs[refsel].set_index(["seed", "fold"])["RMSE"]
        for name, sel in items:
            sub = runs[sel]
            if len(sub) == 0:
                continue
            d = summarise(runs, sel)
            p = "–"
            if name != "PINN-GATv2":
                cur = sub.set_index(["seed", "fold"])["RMSE"]
                common = refr.index.intersection(cur.index)
                if len(common) >= 6 and not np.allclose(refr[common], cur[common]):
                    p = f"{wilcoxon(refr[common], cur[common]).pvalue:.3g}"
            rows.append({"Target": target, "Model": name, "R2": d["R2"], "MAE (cP)": d["MAE"],
                         "RMSE (cP)": d["RMSE"], "R2 SD across folds": d["R2 SD across folds"],
                         "Wilcoxon p vs PINN-GATv2 (RMSE)": p})
    T["Table6_controls"] = pd.DataFrame(rows)

    # Table 7: efficiency ----------------------------------------------------
    rows = []
    for gt in GNN_TYPES:
        sub = runs[(runs.experiment == "E1_main") & (runs.model == f"PINN-{gt}")]
        rows.append({"Model": f"PINN-{gt}",
                     "Trainable parameters (mean over folds)": int(round(sub["params"].mean())) if len(sub) else "–",
                     "Training time per fold (s)": mean_sd(sub["train_time_s"], 1),
                     "Inference latency, 1 sample (ms)": f"{R.store['latency_model'].get(f'PINN-{gt}', np.nan):.2f}",
                     "Device": R.device.upper()})
    T["Table7_efficiency"] = pd.DataFrame(rows)

    # Table S1: fold-wise ----------------------------------------------------
    rows = []
    for name, sel in [(f"PINN-{g}", (runs.experiment == "E1_main") & (runs.model == f"PINN-{g}"))
                      for g in GNN_TYPES] + \
                     [(n, (runs.experiment == "E2_tabular") & (runs.model == n) & (runs.target == "eta_A"))
                      for n in ["RF", "SVR", "MLP"]] + \
                     [("N-only", (runs.experiment == "E3_controls") & (runs.model == "N-only"))]:
        for fold in R.folds:
            sub = runs[sel & (runs.fold == fold["k"])]
            rows.append({"Model": name, "Fold": fold["k"], "Held-out polymer": fold["test_polymer"],
                         "R2": mean_sd(sub["R2"], 4), "MAE (cP)": mean_sd(sub["MAE"], 2),
                         "RMSE (cP)": mean_sd(sub["RMSE"], 2)})
    T["TableS1_foldwise"] = pd.DataFrame(rows)

    # Table S2: model selection on the inner validation family ---------------
    rows = []
    S = pd.DataFrame(R.sel)
    for gt in GNN_TYPES:
        for fold in R.folds:
            chosen = R.choice.get((gt, fold["k"]), DEFAULTS[gt])
            s = S[(S.encoder == gt) & (S.outer_fold == fold["k"])] if len(S) else S
            row = {"Encoder": gt, "Outer fold": fold["k"], "Test family": fold["test_polymer"],
                   "Validation family": s["val_family"].iloc[0] if len(s) else "– (not tuned)",
                   "Chosen setting": json.dumps(chosen)}
            if len(s):
                cj = s["config"].map(json.loads)
                row["Validation RMSE, chosen (cP)"] = f"{s[cj.map(lambda c: c == chosen)].val_RMSE.min():.2f}"
                row["Validation RMSE, default (cP)"] = f"{s[cj.map(lambda c: c == DEFAULTS[gt])].val_RMSE.min():.2f}"
            rows.append(row)
    T["TableS2_model_selection"] = pd.DataFrame(rows)

    # Table S3: previous fixed-setting GNN runs (not tuned) --------------------
    rows = []
    for name in sorted(runs[runs.experiment == "E1_default"].model.unique()):
        sel = (runs.experiment == "E1_default") & (runs.model == name)
        rows.append({"Model": name, **summarise(runs, sel), **paired_p(runs, ours, sel)})
    T["TableS3_default_settings"] = pd.DataFrame(rows)
    return T


def paired_p(runs, sel_ref, sel):
    """Two-sided paired Wilcoxon signed-rank p-values (matched seed and fold) against the
    reference selection, for R2, MAE and RMSE."""
    a = runs[sel_ref].set_index(["seed", "fold"])
    b = runs[sel].set_index(["seed", "fold"])
    common = a.index.intersection(b.index)
    out = {}
    for m in ["R2", "MAE", "RMSE"]:
        p = "–"
        if len(common) >= 6 and not np.allclose(a.loc[common, m], b.loc[common, m]):
            p = f"{wilcoxon(a.loc[common, m], b.loc[common, m]).pvalue:.3g}"
        out[f"p {m} vs PINN-{PROPOSED}"] = p
    out["n pairs"] = len(common)
    return out


def write_tables(T, out):
    tdir = os.path.join(out, "tables")
    os.makedirs(tdir, exist_ok=True)
    md = []
    for name, t in T.items():
        t.to_csv(os.path.join(tdir, f"{name}.csv"), index=False)
        md.append(f"## {name}\n\n" + t.to_markdown(index=False) + "\n")
    with open(os.path.join(tdir, "all_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    try:
        write_docx_tables(T, os.path.join(tdir, "Tables_three_line.docx"))
    except Exception as e:  # python-docx missing is not fatal
        print("DOCX tables skipped:", e)


def write_docx_tables(T, path):
    """Three-line (booktabs) tables: rule above the header, below the header and
    at the bottom; no vertical rules."""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, Mm

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Mm(297), Mm(210)
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Mm(15))

    def borders(cell, top=None, bottom=None):
        tcPr = cell._tc.get_or_add_tcPr()
        b = OxmlElement("w:tcBorders")
        for side, val in (("top", top), ("bottom", bottom), ("left", None), ("right", None)):
            e = OxmlElement(f"w:{side}")
            if val:
                e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(val))
                e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
            else:
                e.set(qn("w:val"), "nil")
            b.append(e)
        tcPr.append(b)

    for name, t in T.items():
        doc.add_paragraph().add_run(name.replace("_", " ")).bold = True
        tab = doc.add_table(rows=len(t) + 1, cols=len(t.columns))
        tab.style = doc.styles["Normal Table"]
        for j, c in enumerate(t.columns):
            cell = tab.cell(0, j)
            cell.text = str(c)
            cell.paragraphs[0].runs[0].bold = True
            borders(cell, top=12, bottom=6)
        for i, (_, r) in enumerate(t.iterrows(), 1):
            for j, v in enumerate(r.values):
                cell = tab.cell(i, j)
                cell.text = "" if (isinstance(v, float) and np.isnan(v)) else str(v)
                borders(cell, bottom=12 if i == len(t) else None)
        for row in tab.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(8)
        doc.add_paragraph()
    doc.save(path)


# %% ----------------------------------------------------------------- figures
MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM     # Elsevier column widths
C_OURS = "#3F6E9B"
C_GREYS = ["#4D4D4D", "#8C8C8C", "#B3B3B3", "#D2D2D2"]
POLY_COL = {"Pectin": "#0072B2", "Xanthan Gum": "#E69F00", "Guar Gum": "#009E73",
            "Sodium Alginate": "#CC79A7", "Kappa-Carrageenan": "#D55E00"}
POLY_MARK = {"Pectin": "o", "Xanthan Gum": "s", "Guar Gum": "^",
             "Sodium Alginate": "D", "Kappa-Carrageenan": "v"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.1,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "figure.dpi": 150,
    })


def save(fig, out, name):
    fdir = os.path.join(out, "figures")
    os.makedirs(fdir, exist_ok=True)
    fig.savefig(os.path.join(fdir, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fdir, f"{name}.png"), bbox_inches="tight", dpi=600)
    plt.close(fig)


def make_figures(runs, R, cfg, out):
    style()
    st = R.store
    seeds = cfg["seeds"]
    folds = R.folds
    df = R.df

    # Fig 2: t-SNE of node embeddings ----------------------------------------
    if "node_emb" in st:
        emb, meta = st["node_emb"]
        perp = max(5, min(15, len(emb) // 4))
        Y = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(emb)
        fig, ax = plt.subplots(figsize=(W1, W1 * 0.85), layout="constrained")
        for p in R.polymers:
            m = (meta.polymer == p).values
            ax.scatter(Y[m, 0], Y[m, 1], s=14, marker=POLY_MARK.get(p, 'o'), color=POLY_COL.get(p, '#555555'),
                       edgecolor="k", linewidth=0.3, label=SHORT.get(p, p) + (" (held out)" if p == folds[0]["test_polymer"] else ""))
        ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(loc="best", handletextpad=0.2, borderaxespad=0.2)
        save(fig, out, "Fig2_tSNE_node_embeddings")

    # Fig 3: parity plots, PINN-GATv2, seed-ensemble mean ----------------------
    fig, axes = plt.subplots(1, 5, figsize=(W2, W2 * 0.24), layout="constrained")
    for ax, fold in zip(axes, folds):
        y = df.iloc[fold["test_idx"]]["eta_A"].values
        P = np.vstack([st["pred"][("E1_main", "PINN-GATv2", "eta_A", s, fold["k"])] for s in seeds])
        yhat = P.mean(0)
        sub = runs[(runs.experiment == "E1_main") & (runs.model == "PINN-GATv2") & (runs.fold == fold["k"])]
        ax.scatter(y, yhat, s=3, alpha=0.5, color=POLY_COL.get(fold["test_polymer"], '#555555'), linewidth=0)
        lo, hi = min(y.min(), yhat.min()), max(y.max(), yhat.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.7)
        ax.set_title(f"Fold {fold['k']}: {SHORT.get(fold['test_polymer'], fold['test_polymer'])}\n"
                     f"R2 = {sub.R2.mean():.3f}" + (f" ± {sub.R2.std(ddof=1):.3f}" if len(sub) > 1 else ""),
                     fontsize=6.5)
        ax.set_xlabel(r"Target $\eta$ (cP)")
    axes[0].set_ylabel(r"Predicted $\hat{\eta}$ (cP)")
    save(fig, out, "Fig3_parity_PINN-GATv2")

    # Fig 4: fold-wise R2 for all models -------------------------------------
    models = [("E1_main", f"PINN-{g}", "eta_A") for g in GNN_TYPES] + \
             [("E2_tabular", n, "eta_A") for n in ["RF", "SVR", "MLP"]] + \
             [("E3_controls", "N-only", "eta_A")]
    colors = [C_OURS, "#6A9BC3", "#9DBEDB", "#CADCEC", "#4D4D4D", "#8C8C8C", "#BDBDBD", "#E3A869"]
    hatches = ["", "", "", "", "///", "...", "xxx", "\\\\\\"]
    fig, ax = plt.subplots(figsize=(W2, W2 * 0.36), layout="constrained")
    x = np.arange(5)
    bw = 0.8 / len(models)
    for i, (exp, name, tgt) in enumerate(models):
        sub = runs[(runs.experiment == exp) & (runs.model == name) & (runs.target == tgt)]
        g = sub.groupby("fold")["R2"]
        mu, sd = g.mean().reindex(range(1, 6)).values, g.std(ddof=1).reindex(range(1, 6)).fillna(0).values
        ax.bar(x - 0.4 + bw * (i + 0.5), mu, bw * 0.92, yerr=sd, color=colors[i], hatch=hatches[i],
               edgecolor="k", linewidth=0.4, label=name.replace("PINN-", "PINN-"),
               error_kw=dict(lw=0.5, capsize=1))
        for xi, v in zip(x - 0.4 + bw * (i + 0.5), mu):
            if v < -1.0:
                ax.text(xi, -0.97, f"{v:.2f}", rotation=90, ha="center", va="bottom", fontsize=5.5,
                        color="w" if colors[i] in ("#4D4D4D", "#8C8C8C") else "k")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x, [f"Fold {f['k']}\n{SHORT.get(f['test_polymer'], f['test_polymer'])}" for f in folds])
    ax.set_ylabel("Held-out R2")
    lo = min(-0.05, np.nanmin(runs[runs.target == "eta_A"].groupby(["experiment", "model", "fold"]).R2.mean()) - 0.05)
    ax.set_ylim(max(lo, -1.0), 1.05)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, out, "Fig4_foldwise_benchmark")

    # Fig 5: convergence (PINN-GATv2) ------------------------------------------
    H = [pd.DataFrame(st["hist"][("E1_main", "PINN-GATv2", "eta_A", s, f["k"])]) for s in seeds for f in folds]
    if H and len(H[0]):
        ep = H[0]["epoch"].values
        L = np.vstack([h["train_mse"].values for h in H])
        Rr = np.vstack([h["test_R2"].values for h in H])
        fig, ax1 = plt.subplots(figsize=(W1, W1 * 0.75), layout="constrained")
        ax1.plot(ep, L.mean(0), color="#2E7D5B", label="Training MSE (scaled)")
        ax1.fill_between(ep, np.percentile(L, 25, 0), np.percentile(L, 75, 0), color="#2E7D5B", alpha=0.2, lw=0)
        ax1.set_yscale("log"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Training MSE (scaled)", color="#2E7D5B")
        ax2 = ax1.twinx(); ax2.spines["right"].set_visible(True)
        ax2.plot(ep, np.median(Rr, 0), color="#C8553A", label="Held-out R2 (median)")
        ax2.fill_between(ep, np.percentile(Rr, 25, 0), np.percentile(Rr, 75, 0), color="#C8553A", alpha=0.2, lw=0)
        ax2.set_ylabel("Held-out R2", color="#C8553A")
        ax2.set_ylim(max(-1, np.percentile(Rr, 5)), 1.0)
        save(fig, out, "Fig5_convergence_PINN-GATv2")

    # Fig 6: learning curves of ablation and controls ------------------------
    curves = [("E1_main", "PINN-GATv2", "D: full PINN-GATv2", C_OURS, "-")]
    for name in sorted(runs[runs.experiment == "E4_ablation"].model.unique()):
        short = {"A": "A: mean pool, concat, raw target", "B": "B: A + standardised target",
                 "C": "C: B + GraphNorm + Hadamard", "E": "E: D without bond-type edges"}[name[0]]
        curves.append(("E4_ablation", name, short, None, "--"))
    curves += [("E3_controls", "N-only", "N-only control", "#E3A869", "-."),
               ("E3_controls", "Process-only", "Process-only control", "#8C8C8C", ":")]
    fig, ax = plt.subplots(figsize=(W15, W15 * 0.5), layout="constrained")
    abl_cols = ["#C9D9EA", "#9DBEDB", "#6A9BC3", "#B07AA1"]
    ai = 0
    for exp, name, lab, col, ls in curves:
        hs = [pd.DataFrame(st["hist"].get((exp, name, "eta_A", s, f["k"]), [])) for s in seeds for f in folds]
        hs = [h for h in hs if len(h)]
        if not hs:
            continue
        Rr = np.vstack([h["test_R2"].values for h in hs])
        if col is None:
            col = abl_cols[ai % 4]; ai += 1
        ax.plot(hs[0]["epoch"], Rr.mean(0), color=col, ls=ls, label=lab)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Mean held-out R2 (folds × seeds)")
    ax.set_ylim(-0.5, 1.0)
    ax.legend(ncol=2, loc="lower right")
    save(fig, out, "Fig6_ablation_learning_curves")

    # Fig 7: loss landscape ---------------------------------------------------
    if "landscape" in st:
        Ls = st["landscape"]
        fig, ax = plt.subplots(figsize=(W1, W1 * 0.85), layout="constrained")
        Z = np.log10(Ls["Z"])
        cs = ax.contourf(Ls["A"], Ls["B"], Z, levels=20, cmap="viridis")
        ax.contour(Ls["A"], Ls["B"], Z, levels=10, colors="w", linewidths=0.3)
        ax.plot(Ls["path"][:, 0], Ls["path"][:, 1], "-o", color="#C8553A", ms=1.5, lw=0.8)
        ax.plot(0, 0, "*", color="w", ms=7, mec="k", mew=0.4)
        cb = fig.colorbar(cs, ax=ax, shrink=0.85); cb.set_label("log10 training loss")
        ax.set_xlabel(f"PC1 ({Ls['var'][0] * 100:.1f}% of trajectory variance)")
        ax.set_ylabel(f"PC2 ({Ls['var'][1] * 100:.1f}%)")
        save(fig, out, "Fig7_loss_landscape_trajectory")

    # Fig 8: integrated-gradients attribution --------------------------------
    keys = [k for k in st["attr"] if k[0] == "E1_main"]
    if keys:
        S = np.vstack([st["attr"][k][0] for k in keys])
        names = NODE_FEATURES + PROCESS_FEATURES
        order = np.argsort(-S.mean(0))
        fig, ax = plt.subplots(figsize=(W1, W1 * 0.75), layout="constrained")
        cols = [("#B5A642" if i < 6 else "#3F8FA6") for i in order]
        ax.barh(np.arange(9), S.mean(0)[order] * 100, xerr=S.std(0, ddof=1)[order] * 100 if len(S) > 1 else None,
                color=cols, edgecolor="k", linewidth=0.4, error_kw=dict(lw=0.5, capsize=1))
        ax.set_yticks(np.arange(9), [names[i] for i in order]); ax.invert_yaxis()
        ax.set_xlabel("Integrated-gradients share (%)")
        sd8 = S.std(0, ddof=1)[order] * 100 if len(S) > 1 else np.zeros(9)
        for i, (v, e) in enumerate(zip(S.mean(0)[order] * 100, sd8)):
            ax.text(v + e + 0.6, i, f"{v:.1f}", va="center", fontsize=6)
        ax.set_xlim(0, (S.mean(0) * 100 + (S.std(0, ddof=1) * 100 if len(S) > 1 else 0)).max() * 1.15)
        ax.legend(handles=[Patch(color="#B5A642", label="Atom features"),
                           Patch(color="#3F8FA6", label="Process inputs")], loc="lower right")
        save(fig, out, "Fig8_integrated_gradients")

        # Fig 9: interaction heatmap
        I = np.mean([st["attr"][k][1] for k in keys], 0)
        In = I / I.max() if I.max() > 0 else I
        fig, ax = plt.subplots(figsize=(W1, W1 * 0.8), layout="constrained")
        im = ax.imshow(In, cmap="YlGnBu", vmin=0, vmax=1)
        for i in range(6):
            for j in range(3):
                ax.text(j, i, f"{In[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="w" if In[i, j] > 0.6 else "k")
        ax.set_xticks(range(3), PROCESS_FEATURES); ax.set_yticks(range(6), NODE_FEATURES)
        cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label(r"Normalised mean $|\partial^2\eta/\partial x\,\partial p|$")
        save(fig, out, "Fig9_interaction_heatmap")

    # Fig 10 / 11: residual violins and ECDF ----------------------------------
    res_all, ab_all = [], []
    for fold in folds:
        y = df.iloc[fold["test_idx"]]["eta_A"].values
        for s in seeds:
            r = st["pred"][("E1_main", "PINN-GATv2", "eta_A", s, fold["k"])] - y
            res_all.append(pd.DataFrame(dict(res=r, fold=f"F{fold['k']}\n{SHORT.get(fold['test_polymer'], fold['test_polymer'])}",
                                             polymer=fold["test_polymer"])))
    RA = pd.concat(res_all)
    fig, ax = plt.subplots(figsize=(W15, W15 * 0.45), layout="constrained")
    labs = RA["fold"].unique()
    parts = ax.violinplot([RA[RA.fold == l]["res"].values for l in labs], showmedians=True, widths=0.8)
    for pc, l in zip(parts["bodies"], labs):
        pc.set_facecolor(POLY_COL.get(RA[RA.fold == l]["polymer"].iloc[0], '#555555')); pc.set_alpha(0.6); pc.set_edgecolor("k"); pc.set_linewidth(0.4)
    for k in ("cmedians", "cmins", "cmaxes", "cbars"):
        parts[k].set_color("k"); parts[k].set_linewidth(0.6)
    ax.axhline(0, color="k", ls="--", lw=0.6)
    ax.set_xticks(range(1, len(labs) + 1), labs); ax.set_ylabel(r"Residual $\hat{\eta} - \eta$ (cP)")
    save(fig, out, "Fig10_residual_violins")

    fig, ax = plt.subplots(figsize=(W1, W1 * 0.75), layout="constrained")
    for p in R.polymers:
        e = np.sort(np.abs(RA[RA.polymer == p]["res"].values))
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=POLY_COL.get(p, '#555555'), label=SHORT.get(p, p))
    allabs = np.abs(RA["res"].values)
    ax.axvline(100, color="grey", ls=":", lw=0.7)
    ax.text(102, 0.05, f"{(allabs < 100).mean() * 100:.0f}% < 100 cP", fontsize=6, color="grey")
    ax.set_xscale("log"); ax.set_xlabel(r"$|\hat{\eta} - \eta|$ (cP)"); ax.set_ylabel("Cumulative fraction")
    ax.legend(loc="upper left")
    save(fig, out, "Fig11_error_ECDF")

    # Fig 12 / 13: response surface and error surface ------------------------
    CC, TT = np.meshgrid(R.probes["surf_C"], R.probes["surf_T"])
    pk = [k for k in st["probe"] if k[0] == "E1_main" and k[1] == "PINN-GATv2"]
    if pk:
        # surface for the fold-1 held-out polymer, seed-ensemble mean
        f1 = folds[0]
        S1 = np.mean([st["probe"][("E1_main", "PINN-GATv2", "eta_A", s, 1)]["surf_pred"] for s in seeds], 0)
        fig = plt.figure(figsize=(W1, W1 * 0.85))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(CC, TT, S1, cmap="viridis", linewidth=0, antialiased=True, alpha=0.95)
        ax.set_xlabel("C (wt%)", labelpad=1); ax.set_ylabel("T (°C)", labelpad=1); ax.set_zlabel(r"$\hat{\eta}$ (cP)", labelpad=2)
        ax.tick_params(pad=0)
        ax.view_init(elev=22, azim=-135)
        save(fig, out, "Fig12_predicted_surface")

        E = []
        for fold in folds:
            N = int(df[df.polymer == fold["test_polymer"]]["N"].iloc[0])
            truth = target_equation(N, CC, TT, 50.0, cfg["beta"])
            Pm = np.mean([st["probe"][("E1_main", "PINN-GATv2", "eta_A", s, fold["k"])]["surf_pred"] for s in seeds], 0)
            E.append(np.abs(Pm - truth))
        Em = np.mean(E, 0)
        fig, ax = plt.subplots(figsize=(W1, W1 * 0.8), layout="constrained")
        cs = ax.contourf(CC, TT, Em, levels=15, cmap="Reds")
        cb = fig.colorbar(cs, ax=ax); cb.set_label(r"Mean $|\hat{\eta} - \eta|$ over folds (cP)")
        ax.set_xlabel("C (wt%)"); ax.set_ylabel("T (°C)")
        save(fig, out, "Fig13_error_surface")

    # Fig 14 / 15: extrapolation and seed-ensemble uncertainty ---------------
    Cl = R.probes["line_C"]
    fig, axes = plt.subplots(1, 5, figsize=(W2, W2 * 0.26), layout="constrained", sharey=False)
    variants = [("E5_penalties", "None (λ=0)", "No penalty", "#8C8C8C", "--"),
                ("E1_main", "PINN-GATv2", "λT = 0.1", C_OURS, "-"),
                ("E5_penalties", "All three", "All penalties", "#C8553A", "-.")]
    for ax, fold in zip(axes, folds):
        N = int(df[df.polymer == fold["test_polymer"]]["N"].iloc[0])
        truth = target_equation(N, Cl, 25.0, 10.0, cfg["beta"])
        ax.plot(Cl, truth, "k-", lw=1.4, label="Target equation")
        for exp, name, lab, col, ls in variants:
            P = [st["probe"][(exp, name, "eta_A", s, fold["k"])]["line_pred"] for s in seeds
                 if (exp, name, "eta_A", s, fold["k"]) in st["probe"]]
            if P:
                ax.plot(Cl, np.mean(P, 0), color=col, ls=ls, label=lab)
        ax.axvspan(5.0, Cl.max(), color="0.92", zorder=0)
        ax.set_title(f"Fold {fold['k']}: {SHORT.get(fold['test_polymer'], fold['test_polymer'])}", fontsize=6.5)
        ax.set_xlabel("C (wt%)")
    axes[0].set_ylabel(r"$\eta$ (cP) at 25 °C, $\dot{\gamma}$ = 10 s$^{-1}$")
    axes[0].legend(loc="upper left", fontsize=5.5)
    save(fig, out, "Fig14_concentration_extrapolation")

    fig, axes = plt.subplots(1, 5, figsize=(W2, W2 * 0.26), layout="constrained")
    for ax, fold in zip(axes, folds):
        N = int(df[df.polymer == fold["test_polymer"]]["N"].iloc[0])
        truth = target_equation(N, Cl, 25.0, 10.0, cfg["beta"])
        P = np.vstack([st["probe"][("E1_main", "PINN-GATv2", "eta_A", s, fold["k"])]["line_pred"] for s in seeds])
        mu = P.mean(0)
        sd = P.std(0, ddof=1) if len(P) > 1 else np.zeros_like(mu)
        ax.fill_between(Cl, mu - 2 * sd, mu + 2 * sd, color=C_OURS, alpha=0.25, lw=0, label="±2 SD (seed ensemble)")
        ax.plot(Cl, mu, color=C_OURS, label="Ensemble mean")
        ax.plot(Cl, truth, "k--", lw=0.8, label="Target equation")
        ax.axvline(5.0, color="grey", ls=":", lw=0.7)
        ax.set_title(f"Fold {fold['k']}: {SHORT.get(fold['test_polymer'], fold['test_polymer'])}", fontsize=6.5)
        ax.set_xlabel("C (wt%)")
    axes[0].set_ylabel(r"$\eta$ (cP)")
    axes[0].legend(loc="upper left", fontsize=5.5)
    save(fig, out, "Fig15_ensemble_uncertainty")

    # Fig 16: regime classification on out-of-range points --------------------
    yt, yp = [], []
    for fold in folds:
        truth = R.extrap_truth(fold["test_polymer"])
        P = np.mean([st["probe"][("E1_main", "PINN-GATv2", "eta_A", s, fold["k"])]["ext_pred"] for s in seeds], 0)
        yt.append(truth); yp.append(P)
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    thr = float(np.median(yt))
    cm = confusion_matrix(yt >= thr, yp >= thr, labels=[False, True])
    acc = np.trace(cm) / cm.sum()
    fig, ax = plt.subplots(figsize=(W1 * 0.8, W1 * 0.7), layout="constrained")
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="w" if cm[i, j] > cm.max() / 2 else "k")
    labs = [f"< {thr:.0f} cP", f"≥ {thr:.0f} cP"]
    ax.set_xticks([0, 1], labs); ax.set_yticks([0, 1], labs)
    ax.set_xlabel("Predicted regime"); ax.set_ylabel("Target regime")
    ax.set_title(f"Accuracy {acc * 100:.1f}% (n = {cm.sum()})", fontsize=7)
    save(fig, out, "Fig16_regime_confusion")
    return dict(regime_threshold_cP=thr, regime_accuracy=float(acc), regime_n=int(cm.sum()),
                frac_abs_err_below_100cP=float((np.abs(RA["res"].values) < 100).mean()))


# %% -------------------------------------------------------------------- main
def environment():
    import sklearn, matplotlib as mpl, rdkit, torch_geometric
    return dict(python=sys.version.split()[0], platform=platform.platform(),
                cpu=platform.processor() or platform.machine(),
                torch=torch.__version__, torch_geometric=torch_geometric.__version__,
                rdkit=rdkit.__version__, sklearn=sklearn.__version__,
                matplotlib=mpl.__version__, numpy=np.__version__,
                cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")


def speed_test(cfg, out, log, epochs=4):
    """Times PINN-GATv2 (fold 1, lambda_T = 0.1) on each available device."""
    df, graphs, _ = build_dataset(cfg)
    folds = make_folds(df)
    fd = FoldData(df, folds[0], graphs, list(graphs.keys()))
    c = dict(cfg, epochs=epochs)
    res = {}
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        train_model(PINNModel(PROPOSED), fd, dict(c, epochs=1), 42, (0.1, 0, 0), dev)   # warm-up
        t0 = time.perf_counter()
        train_model(PINNModel(PROPOSED), fd, c, 42, (0.1, 0, 0), dev, history=True)
        res[dev] = (time.perf_counter() - t0) / epochs
        log(f"SPEED {dev}: {res[dev]:.3f} s per epoch")
    best = min(res, key=res.get)
    info = dict(seconds_per_epoch=res, best=best,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
                est_full_hours=round(res[best] * 100 * 600 / 3600 * 1.15, 2))
    log("SPEED TEST", json.dumps(info))
    with open(os.path.join(out, "speed_test.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--smiles-set", choices=["original", "ionised"], default="original")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--speed-test", action="store_true",
                    help="time PINN-GATv2 training on CPU and GPU, write speed_test.json, then exit")
    ap.add_argument("--smiles-csv", default=None,
                    help="path to hydrocolloid_smiles.csv (Name,SMILES); overrides --smiles-set")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--previous-results", default=None,
                    help="folder with runs.csv and store.pt of the previous full run "
                         "(encoder-independent baselines are reused from it)")
    ap.add_argument("--gatv2-selection", default=None,
                    help="selection.csv of an earlier run (reused instead of repeating the GATv2 selection)")
    ap.add_argument("--tune", nargs="*", default=GNN_TYPES, choices=GNN_TYPES,
                    help="encoders that get the inner-validation selection (default: all four)")
    args = ap.parse_args(argv)

    cfg = get_config(args.mode)
    cfg["smiles_set"] = args.smiles_set
    cfg["smiles_csv"] = args.smiles_csv
    cfg["device"] = args.device
    cfg["previous_results"] = args.previous_results
    cfg["gatv2_selection"] = args.gatv2_selection
    cfg["tune"] = sorted(set(args.tune) | {PROPOSED})
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.seeds:
        cfg["seeds"] = args.seeds
        cfg["sweep_seeds"] = [s for s in cfg["sweep_seeds"] if s in args.seeds] or args.seeds[:1]
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    log = Logger(os.path.join(args.out, "run_log.txt"))
    env = environment()
    log("ENVIRONMENT", json.dumps(env, indent=1))
    log("CONFIG", json.dumps(cfg, indent=1))

    if args.speed_test:
        return speed_test(cfg, args.out, log)

    R = Runner(cfg, args.out, log)
    ddir = os.path.join(args.out, "data")
    os.makedirs(ddir, exist_ok=True)
    R.df.to_csv(os.path.join(ddir, "benchmark_dataset.csv"), index=False)
    R.attrs.to_csv(os.path.join(ddir, "graph_attributes.csv"), index=False)
    log("FOLDS", [(f["k"], f["test_polymer"]) for f in R.folds])
    log(R.attrs[["Hydrocolloid", "Heavy atoms N", "Ring atoms", "Net formal charge"]].to_string(index=False))

    R.run_all()
    runs = pd.DataFrame(R.rows)
    T = build_tables(runs, R, cfg)
    write_tables(T, args.out)
    facts = make_figures(runs, R, cfg, args.out)
    facts["environment"] = env
    with open(os.path.join(args.out, "key_facts.json"), "w") as f:
        json.dump(facts, f, indent=1)
    for name, t in T.items():
        log(f"\n=== {name} ===\n" + t.to_string(index=False))
    log("Key facts:", json.dumps({k: v for k, v in facts.items() if k != "environment"}))
    return R, runs, T


if __name__ == "__main__":
    main()
