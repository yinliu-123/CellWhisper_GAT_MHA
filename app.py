import pandas as pd
import streamlit as st
import torch

from inference import ASSETS, PAIR_FIELDS, Predictor
from inputs import drug_file, expression_file, pair_file, score

st.set_page_config(page_title="CellWhisper", page_icon="🧬", layout="wide")
st.title("CellWhisper · Drug response")
st.write("Predict PRISM dose–response AUC for cancer cell lines using CellWhisperer GAT–MHA.")
st.caption("Pretrained checkpoint · Epoch 26 · Research use · Runs on this computer")


@st.cache_resource
def model_for(device):
    return Predictor(device=device)


with st.sidebar:
    st.header("Settings")
    device = st.selectbox("Compute device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    st.caption("Files and predictions are processed locally.")
    st.header("CSV templates")
    st.download_button("Drug list", "drug_id,smiles\nexample,CC(=O)Oc1ccccc1C(=O)O\n",
                       "drugs_template.csv", "text/csv")
    st.download_button("Expression counts",
                       "gene_id,sample_a,sample_b\nENSG00000000003,120,90\nENSG00000000005,45,31\n",
                       "expression_template.csv", "text/csv")

try:
    predictor = model_for(device)
except (ValueError, OSError, RuntimeError) as error:
    st.error(f"Could not initialize the model. Check the README for asset setup. {error}")
    st.stop()


def render_results(state_key, filename):
    if state_key in st.session_state:
        result, coverage = st.session_state[state_key]
        st.dataframe(result, use_container_width=True, hide_index=True)
        st.download_button("Download predictions", result.to_csv(index=False), filename, "text/csv")
        if coverage is not None:
            st.subheader("Expression mapping")
            st.dataframe(coverage, use_container_width=True, hide_index=True)
            st.download_button("Download mapping summary", coverage.to_csv(index=False),
                               "expression_coverage.csv", "text/csv")


def clear_predictions():
    st.session_state.pop("predictions", None)


demo, predict = st.tabs(["Quick demo", "Predict"])
with demo:
    st.subheader("Try a bundled example")
    st.write("Compare pretrained predictions with observed PRISM AUC and the archived predictions.")
    examples = st.radio("Examples", ["One pair", "All eight pairs"], horizontal=True)
    if st.button("Run demo", type="primary"):
        try:
            st.session_state["demo_results"] = (predictor.demo(examples == "All eight pairs"), None)
        except (ValueError, RuntimeError, AssertionError) as error:
            st.session_state.pop("demo_results", None)
            st.error(str(error))
    render_results("demo_results", "demo_predictions.csv")

with predict:
    st.subheader("Build your pair list")
    st.write("Download the catalogs, copy the IDs you want into the pair list, and add one row per prediction.")
    drugs = predictor.drugs.reset_index().rename(columns={"broad_id": "drug_id", "name": "drug_name"})
    drugs = drugs[["drug_id", "drug_name"]].sort_values("drug_name")
    cells = pd.DataFrame({"cell_line_id": predictor.embeddings.index})
    cells["cell_line_name"] = cells.cell_line_id.map(predictor.cells).fillna(cells.cell_line_id)
    cells = cells.sort_values("cell_line_name")
    example = pd.read_csv(ASSETS / "demo.csv").head(1).rename(
        columns={"broad_id": "drug_id", "depmap_id": "cell_line_id"},
    )
    left, middle, right = st.columns(3)
    left.download_button("Available drugs", drugs.to_csv(index=False), "available_drugs.csv", "text/csv")
    middle.download_button("Available cell lines", cells.to_csv(index=False),
                           "available_cell_lines.csv", "text/csv")
    right.download_button("Example pair list", example[PAIR_FIELDS].to_csv(index=False),
                          "pairs_template.csv", "text/csv")

    pair_upload = st.file_uploader("Upload pair list", type="csv", on_change=clear_predictions)
    st.caption("Required columns: drug_id and cell_line_id. Repeat either ID across rows to run a batch.")
    counts = None
    custom_drugs = {}
    try:
        with st.expander("Use custom drugs or expression profiles"):
            left, right = st.columns(2)
            with left:
                st.markdown("**Custom drugs**")
                upload = st.file_uploader("Drug CSV", type="csv", on_change=clear_predictions)
                if upload is not None:
                    custom_drugs = drug_file(upload)
                name = st.text_input("Custom drug ID", on_change=clear_predictions).strip()
                smiles = st.text_input("SMILES", on_change=clear_predictions).strip()
                if name and smiles:
                    if name in custom_drugs:
                        raise ValueError(f"Custom drug ID {name} is already in the drug CSV.")
                    custom_drugs[name] = smiles
            with right:
                st.markdown("**Custom expression**")
                upload = st.file_uploader("Raw-count expression CSV", type="csv", on_change=clear_predictions)
                st.caption("Use the sample column name as cell_line_id in your pair list.")
                if not (ASSETS / "genes.json").is_file():
                    st.info("Install the expression encoder assets to use uploads.")
                if upload is not None:
                    counts = expression_file(upload)
        pairs = pair_file(pair_upload) if pair_upload is not None else []
        if pairs:
            st.caption(f"{len(pairs):,} pair rows loaded. Lower AUC indicates stronger predicted PRISM response.")
        if st.button("Predict AUC", type="primary", disabled=not pairs):
            st.session_state.pop("predictions", None)
            with st.spinner("Preparing inputs and scoring pairs…"):
                st.session_state["predictions"] = score(predictor, pairs, custom_drugs, counts)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(str(error))
    render_results("predictions", "predictions.csv")
