"""CSV inputs shared by the local app and command line."""
from inference import MAX_PAIRS, PAIR_FIELDS, read_csv


def drug_file(stream):
    frame = read_csv(stream, ["drug_id", "smiles"])
    if frame.drug_id.duplicated().any() or not frame.drug_id.all() or not frame.smiles.all():
        raise ValueError("Drug IDs and SMILES must be nonempty, and drug IDs must be unique.")
    return dict(zip(frame.drug_id, frame.smiles))


def expression_file(stream):
    frame = read_csv(stream, ["gene_id"]).set_index("gene_id")
    if not len(frame.columns) or not frame.index.to_series().all():
        raise ValueError("Include nonempty gene IDs and at least one sample column.")
    return frame


def pair_file(stream):
    frame = read_csv(stream, PAIR_FIELDS)
    if len(frame) > MAX_PAIRS or not frame[PAIR_FIELDS].ne("").all().all():
        raise ValueError(f"Provide at most {MAX_PAIRS:,} pairs with nonempty IDs.")
    return list(frame[PAIR_FIELDS].itertuples(index=False, name=None))


def score(predictor, pairs, custom_drugs, counts):
    cells = list(dict.fromkeys(cell for _, cell in pairs if counts is not None and cell in counts))
    vectors, coverage = predictor.encode_counts(counts[cells]) if cells else ({}, None)
    return predictor.predict(pairs, custom_drugs, vectors), coverage
