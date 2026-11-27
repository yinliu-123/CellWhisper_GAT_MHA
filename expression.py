"""Encode expression with the same preprocessing and weights as training."""
import json
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_nonlinear = nn.Sequential(
            nn.Linear(512, 2048, bias=False), nn.BatchNorm1d(2048),
            nn.ReLU(), nn.Linear(2048, 2048),
        )
        self.feature_shortcut = nn.Linear(512, 2048)
        self.feature_block_ln = nn.LayerNorm(2048)

    def forward(self, features):
        return self.feature_block_ln(self.feature_nonlinear(features) + self.feature_shortcut(features))


def rank_counts(frame, genes):
    """Return token sequences and coverage for a genes-by-samples count table."""
    vocab = genes["token_dictionary"]
    medians = genes["gene_median_dictionary"]
    canonical = genes["ensembl_mapping_dict"]
    entrez = genes["entrez"]
    numeric = frame.apply(lambda column: np.asarray(column, dtype=np.float64))
    values = numeric.to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Expression values must be finite, nonnegative integer raw counts.")

    mapped = []
    for label in numeric.index.astype(str).str.strip():
        direct = re.fullmatch(r"(ENSG[0-9]+(?:_PAR_Y)?)(?:\.[0-9]+)?", label)
        suffix = re.search(r"\((\d+)\)$", label)
        gene = direct[1] if direct else entrez.get(suffix[1] if suffix else label)
        mapped.append(canonical.get(gene, gene))
    keep = [gene in vocab and gene in medians for gene in mapped]
    numeric.index = mapped
    grouped = numeric.loc[keep].groupby(level=0, sort=True).sum()
    tokens = np.asarray([vocab[g] for g in grouped.index], dtype=np.int64)
    scales = np.asarray([medians[g] for g in grouped.index])

    sequences, coverage = {}, []
    for sample, counts in grouped.items():
        array = counts.to_numpy()
        positive = np.flatnonzero(array > 0)
        if not len(positive):
            raise ValueError(f"{sample} has no positive counts for recognized genes.")
        ranked = np.argsort(-(array[positive] / scales[positive]), kind="stable")
        sequences[sample] = torch.from_numpy(tokens[positive[ranked[:2048]]])
        coverage.append({
            "cell_line_id": sample, "input_gene_rows": len(frame),
            "mapped_gene_rows": sum(keep), "distinct_mapped_genes": len(grouped),
            "positive_mapped_genes": len(positive), "input_tokens": len(sequences[sample]),
        })
    return sequences, coverage


class ExpressionEncoder:
    def __init__(self, assets, device):
        from transformers import BertForMaskedLM

        self.device = device
        self.bert = BertForMaskedLM.from_pretrained(
            assets / "geneformer", local_files_only=True,
        ).bert.to(device).eval()
        self.projection = Projection()
        self.projection.load_state_dict(torch.load(
            assets / "projection.pt", map_location="cpu", weights_only=True,
        ))
        self.projection.to(device).eval()

    @torch.inference_mode()
    def encode(self, sequences, pad_token):
        result = {}
        ids = list(sequences)
        for start in range(0, len(ids), 4):
            batch = ids[start:start + 4]
            tokens = nn.utils.rnn.pad_sequence(
                [sequences[key] for key in batch], batch_first=True, padding_value=pad_token,
            ).to(self.device)
            mask = tokens.ne(pad_token)
            hidden = self.bert(
                input_ids=tokens, attention_mask=mask, output_hidden_states=True,
            ).hidden_states[-2]
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            vectors = F.normalize(self.projection(pooled), dim=1).cpu()
            result.update(zip(batch, vectors))
        return result


def load_genes(assets):
    return json.loads((assets / "genes.json").read_text(encoding="utf-8"))
