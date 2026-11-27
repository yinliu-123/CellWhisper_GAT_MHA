"""Launch the loopback-only app with installed dependencies."""
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    # Reuse the original workspace's vendored dependencies when present.
    vendor = ROOT.parent / ".project_packages"
    for module, folder in (("torch_geometric", vendor),
                           ("transformers", vendor / "transcriptome_embeddings")):
        if folder.is_dir() and importlib.util.find_spec(module) is None:
            sys.path.append(str(folder))
    os.chdir(ROOT)
    from streamlit.web.cli import main
    sys.argv = ["streamlit", "run", str(ROOT / "app.py"), *sys.argv[1:]]
    main()
