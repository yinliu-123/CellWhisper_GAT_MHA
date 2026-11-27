"""Shared local inference for the browser app and CLI."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
import torch
from torch import nn
from torch_geometric.data import Batch, Data

from architecture import TokenInteractionModel
from expression import ExpressionEncoder, load_genes, rank_counts
from xgdp_atom_features import get_ecfp_node_features

ASSETS = Path(__file__).resolve().parent / "assets"
MODEL = "CellWhisperer_GAT_MHA"
PAIR_FIELDS = ["drug_id", "cell_line_id"]
MAX_PAIRS = 100_000


def read_csv(stream, leading_columns):
    frame = pd.read_csv(stream, header=None, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    header = frame.iloc[0].str.strip().tolist()
    if not all(header) or len(set(header)) != len(header):
        raise ValueError("CSV headers must be nonempty and unique.")
    if not set(leading_columns).issubset(header):
        raise ValueError(f"Expected CSV columns: {', '.join(leading_columns)}.")
    frame = frame.iloc[1:].copy()
    frame.columns = header
    if frame.empty:
        raise ValueError("CSV must have at least one data row.")
    return frame.apply(lambda column: column.str.strip())


def prepare_drug(smiles):
    if sys.implementation.name != "cpython" or sys.hash_info.width != 64:
        raise ValueError("Custom SMILES require 64-bit CPython for XGDP graph features.")
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or not molecule.GetNumAtoms():
            raise ValueError("Enter a valid SMILES structure.")
        if molecule.GetNumAtoms() > 256:
            raise ValueError("Custom structures may contain up to 256 atoms.")
        canonical = Chem.MolToSmiles(molecule)
        molecule = Chem.MolFromSmiles(canonical)
        try:
            features = get_ecfp_node_features(canonical, 4, None, True)
        except (ValueError, IndexError) as error:
            raise ValueError("This structure has unsupported atom or bond features.") from error
    edges = sorted(
        edge for bond in molecule.GetBonds()
        for edge in ((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
                     (bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()))
    )
    return Data(x=torch.from_numpy(np.asarray(features, dtype=np.float32)),
                edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous())


class Predictor:
    def __init__(self, assets=ASSETS, device="cpu"):
        self.assets = Path(assets)
        self.device = torch.device(device)
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.drugs = pd.read_csv(self.assets / "drugs.csv").set_index("broad_id")
        self.cells = pd.read_csv(self.assets / "cells.csv").set_index("ModelID").CellLineName
        self.embeddings = pd.read_csv(self.assets / "embeddings.csv", index_col=0)
        self.graphs = {
            key: Data(x=x.float(), edge_index=edges.long())
            for key, (x, edges) in torch.load(
                self.assets / "graphs.pt", map_location="cpu", weights_only=True,
            ).items()
        }
        self.model = TokenInteractionModel()
        self.model.cell_encoder = nn.Sequential(
            nn.Flatten(start_dim=1), nn.Linear(2048, 32 * 128),
            nn.Unflatten(1, (32, 128)), nn.LayerNorm(128),
        )
        checkpoint = torch.load(self.assets / "response.pt", map_location="cpu", weights_only=True)
        if checkpoint["epoch"] != 26 or checkpoint["fusion"] != "cellwhisperer":
            raise ValueError("Expected the CellWhisperer epoch 26 checkpoint.")
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.to(self.device).eval()
        self.encoder = None

    def encode_counts(self, frame):
        if not (self.assets / "genes.json").is_file():
            raise ValueError("Install the optional encoder assets to score expression uploads.")
        genes = load_genes(self.assets)
        sequences, coverage = rank_counts(frame, genes)
        if self.encoder is None:
            self.encoder = ExpressionEncoder(self.assets, self.device)
        return self.encoder.encode(sequences, genes["token_dictionary"]["<pad>"]), pd.DataFrame(coverage)

    @torch.inference_mode()
    def predict(self, pairs, custom_drugs=None, custom_cells=None):
        custom_drugs = custom_drugs or {}
        custom_cells = custom_cells or {}
        if not 0 < len(pairs) <= MAX_PAIRS:
            raise ValueError(f"Provide between 1 and {MAX_PAIRS:,} pairs.")
        drug_ids, cell_ids = map(set, zip(*pairs))
        missing_drugs = drug_ids.difference(self.drugs.index, custom_drugs)
        missing_cells = cell_ids.difference(self.embeddings.index, custom_cells)
        if missing_drugs or missing_cells:
            raise ValueError(f"Unknown drug IDs: {', '.join(sorted(missing_drugs)[:10]) or 'none'}. "
                             f"Unknown cell IDs: {', '.join(sorted(missing_cells)[:10]) or 'none'}.")
        if set(custom_drugs).intersection(self.drugs.index) or set(custom_cells).intersection(self.embeddings.index):
            raise ValueError("Custom IDs must differ from bundled IDs.")
        graphs = {key: prepare_drug(custom_drugs[key]) if key in custom_drugs
                  else self.graphs[self.drugs.at[key, "graph_id"]] for key in drug_ids}
        vectors = {key: custom_cells[key] if key in custom_cells else torch.from_numpy(
            self.embeddings.loc[key].to_numpy(dtype=np.float32)) for key in cell_ids}
        scores = []
        for start in range(0, len(pairs), 16):
            subset = pairs[start:start + 16]
            graphs_batch = Batch.from_data_list([graphs[drug] for drug, _ in subset]).to(self.device)
            expression_batch = torch.stack([vectors[cell] for _, cell in subset])[:, None].to(self.device)
            scores.extend(self.model(graphs_batch, expression_batch).cpu().tolist())
        if not np.isfinite(scores).all():
            raise ValueError("The model produced a non-finite prediction.")
        result = pd.DataFrame(pairs, columns=PAIR_FIELDS)
        result["drug_name"] = [self.drugs.at[key, "name"] if key in self.drugs.index else key
                               for key in result.drug_id]
        result["cell_line_name"] = [self.cells.get(key, key) if key not in custom_cells else key
                                     for key in result.cell_line_id]
        result["drug_source"] = ["uploaded" if key in custom_drugs else "catalog" for key in result.drug_id]
        result["expression_source"] = ["uploaded" if key in custom_cells else "catalog"
                                       for key in result.cell_line_id]
        result["predicted_auc"] = scores
        result["model"] = MODEL
        result["checkpoint_epoch"] = 26
        return result

    def demo(self, all_examples=True):
        reference = pd.read_csv(self.assets / "demo.csv")
        if not all_examples:
            reference = reference.head(1)
        result = self.predict(list(zip(reference.broad_id, reference.depmap_id)))
        np.testing.assert_allclose(result.predicted_auc, reference.predicted_auc, atol=3e-5, rtol=1e-5)
        return result.assign(observed_auc=reference.auc, archived_prediction=reference.predicted_auc)
