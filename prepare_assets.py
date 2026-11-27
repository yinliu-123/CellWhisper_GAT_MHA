"""Prepare local app assets from the original project workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil

import pandas as pd
import torch

APP = Path(__file__).resolve().parent
RUN = "2026-11-23_223256_full_cellwhisperer_mha_full_seed42_cfb7a9_cap30"


def prepare(root, assets, demo_only):
    run = root / "results" / RUN / "cellwhisperer"
    expression = root / "results/full_raw_count_cellwhisperer"
    drugs = root / "data/processed/drug_gnn_inputs"
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run / "checkpoints/best_weights.pt", assets / "response.pt")
    shutil.copyfile(expression / "cellwhisperer_clip_v1_raw_counts.csv", assets / "embeddings.csv")
    catalog = pd.read_csv(drugs / "drug_graph_mapping.csv")
    catalog[["broad_id", "name", "graph_id", "canonical_smiles"]].dropna(
        subset=["graph_id", "canonical_smiles"]
    ).to_csv(assets / "drugs.csv", index=False)
    cells = pd.read_csv(root / "DepMap_expression/Model.csv", usecols=["ModelID", "CellLineName"])
    cells.to_csv(assets / "cells.csv", index=False)
    graphs = torch.load(drugs / "graph_tensors.pt", map_location="cpu", weights_only=True)
    torch.save({key: (value["x"].byte(), value["edge_index"].int())
                for key, value in graphs.items()}, assets / "graphs.pt")
    pairs = pd.read_csv(run / "predictions/validation_best.csv").sort_values("pair_order").head(8)
    pairs[["broad_id", "depmap_id", "auc", "predicted_auc"]].to_csv(assets / "demo.csv", index=False)
    if demo_only:
        return

    models = root / "tmp/10_embedding_models"
    provenance = json.loads((expression / "provenance.json").read_text(encoding="utf-8"))
    for name, expected in provenance["model_file_sha256"].items():
        with (models / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Encoder asset differs from training: {name}")
    dictionaries = models / "geneformer/gene_dictionaries_30m"
    values = {}
    for name in ("gene_median_dictionary", "token_dictionary", "ensembl_mapping_dict"):
        # These are the original, hash-verified training files. Runtime uses JSON.
        with (dictionaries / f"{name}_gc30M.pkl").open("rb") as stream:
            values[name] = pickle.load(stream)
    hgnc = pd.read_csv(models / "hgnc_complete_set.txt", sep="\t", dtype=str,
                       usecols=["entrez_id", "ensembl_gene_id"]).dropna().drop_duplicates()
    unambiguous = hgnc.loc[~hgnc.entrez_id.duplicated(keep=False)]
    values["entrez"] = dict(zip(unambiguous.entrez_id, unambiguous.ensembl_gene_id))
    (assets / "genes.json").write_text(json.dumps(values, default=lambda value: value.item()), encoding="utf-8")
    shutil.copyfile(models / "cellwhisperer_projection.pt", assets / "projection.pt")
    shutil.copyfile(expression / "provenance.json", assets / "encoder_provenance.json")
    backbone = assets / "geneformer"
    backbone.mkdir(exist_ok=True)
    for name in ("config.json", "pytorch_model.bin"):
        shutil.copyfile(models / "geneformer-12L-30M" / name, backbone / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=APP.parent)
    parser.add_argument("--demo-only", action="store_true", help="Skip raw-count encoder assets")
    args = parser.parse_args()
    prepare(args.project, APP / "assets", args.demo_only)
