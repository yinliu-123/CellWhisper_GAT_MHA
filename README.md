# CellWhisper GAT–MHA

Predict PRISM dose–response AUC for a drug and a cancer cell line using the pretrained CellWhisperer GAT–MHA checkpoint (epoch 26). The app runs on your computer and opens in your browser. Once dependencies and assets are installed, you can run predictions offline.

## 1. Set up the app

Use **64-bit CPython 3.12** and Git. Open a terminal and clone the repository.

```text
git clone https://github.com/yinliu-123/CellWhisper_GAT_MHA.git
cd CellWhisper_GAT_MHA
```

If you downloaded the source ZIP, extract it and open a terminal in the extracted directory.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Get `CellWhisper-assets.zip` from the project maintainer and extract it into the repository root. The full ZIP is about 218 MB. After extraction, check that `assets/response.pt`, `assets/demo.csv`, and `assets/geneformer/config.json` are present. The Geneformer files are required for uploaded raw counts. The built-in demo and catalog predictions use the precomputed embeddings in the bundle.

From the repository root, launch with the virtual environment's Python.

```powershell
.\.venv\Scripts\python.exe launch.py
```

On macOS or Linux, run `.venv/bin/python launch.py`. Open [localhost:8501](http://127.0.0.1:8501). If port 8501 is in use, append `--server.port 8502` and open the URL printed in the terminal. CPU is the default. The app offers CUDA when the installed PyTorch build detects a compatible GPU. Press Ctrl+C in the terminal to stop the app.

## 2. Run the demo

1. Open **Quick demo**.
2. Choose **One pair** for a quick check or **All eight pairs** for the full demo.
3. Click **Run demo**. The results show the current predicted AUC, observed PRISM AUC, and the prediction archived from the original model run.
4. Click **Download predictions** to save the CSV.

The demo checks numerical agreement with the archived predictions. Lower AUC means stronger predicted response in the PRISM assay. This model predicts on the training scale, so AUC can exceed 1.

## 3. Predict with catalog inputs

1. Open **Predict** and download **Available drugs**, **Available cell lines**, and **Example pair list**.
2. Edit the example pair list using the IDs in the catalog CSVs. Keep the two headers and save as CSV. A two-row example is below.

   ```csv
   drug_id,cell_line_id
   BRD-K68502831-001-01-2,ACH-000587
   BRD-K72703948-001-10-1,ACH-000885
   ```

3. Upload the edited file under **Upload pair list** and click **Predict AUC**.
4. Download the predictions. The file contains one result per uploaded row, in the same order.

Use one row for a single prediction. To score one drug across several cell lines, repeat its ID on successive rows and change the cell-line ID. For multiple drugs against one cell line, repeat the cell-line ID. For a larger batch, list every combination you want scored.

## 4. Predict with custom inputs

Open **Use custom drugs or expression profiles** in the **Predict** tab. The same pair list can include catalog IDs and custom IDs.

### New drugs

Enter a custom ID and SMILES in the app or upload a CSV with the following columns. Each ID must be unique and differ from catalog IDs.

```csv
drug_id,smiles
my_drug,CC(=O)Oc1ccccc1C(=O)O
```

Reference `my_drug` as the `drug_id` in your pair list.

### New expression profiles

Upload a **genes-by-samples** CSV with a `gene_id` column and one column per cell line or sample. Use nonnegative integer human RNA-seq raw read counts. Human Ensembl IDs, Entrez IDs, and DepMap-style labels such as `TSPAN6 (7105)` are supported.

```csv
gene_id,sample_a,sample_b
ENSG00000000003,120,90
ENSG00000000005,45,31
```

This example shows the layout. Use a transcriptome-wide profile for inference. To score `my_drug` against both samples, upload this separate pair list.

```csv
drug_id,cell_line_id
my_drug,sample_a
my_drug,sample_b
```

After prediction, check **Expression mapping** for how many gene rows mapped and how many tokens entered the encoder. The upload limit is 50 MB per file. For a DepMap-style matrix with about 60,000 genes, this is roughly 300 sample columns. Encoding time increases with the number of uploaded profiles, especially on CPU.

## Command line

With the virtual environment active, use the same pretrained inference without opening a browser.

```text
python cli.py demo --output demo.csv
python cli.py predict --pairs pairs.csv --output predictions.csv
python cli.py predict --pairs pairs.csv --drugs drugs.csv --expression counts.csv --output predictions.csv --coverage-output coverage.csv
```

Put `--device cuda` before the subcommand to request GPU execution.

## Assets and provenance

The source and pretrained assets are kept separately. The ZIP includes the response checkpoint, drug graphs and catalog, cell-line catalog, precomputed expression embeddings, demo references, and raw-count encoder. Drug featurization follows XGDP. Cell-line and response data derive from DepMap and PRISM. [XGDP source](https://github.com/SCSE-Biomedical-Computing-Group/XGDP) · [DepMap portal](https://depmap.org/portal/)

The raw-count encoder uses the Geneformer 12-layer backbone and CellWhisperer CLIP v1 projection. Encoder revisions and hashes are in `assets/encoder_provenance.json`. Maintainers with the original project workspace can rebuild the assets with `python prepare_assets.py --project PATH_TO_ORIGINAL_PROJECT`. The `--demo-only` option prepares the files needed for catalog predictions and the demo.
