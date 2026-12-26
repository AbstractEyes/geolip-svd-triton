"""Validate Colab notebooks JSON schema, nbformat, Python syntax, and GPU cleanup hygiene."""

import ast
import glob
import json
import os


def test_colab_notebooks_valid_json_and_python_syntax():
    nb_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "notebooks")
    nb_paths = sorted(glob.glob(os.path.join(nb_dir, "*.ipynb")))
    assert len(nb_paths) == 2, f"Expected 2 notebooks, found {nb_paths}"

    for path in nb_paths:
        with open(path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        assert nb["nbformat"] == 4
        assert "cells" in nb and len(nb["cells"]) >= 8

        all_code = []
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            # Strip IPython line magics/shell escapes before AST parsing
            cleaned = "\n".join(
                line for line in src.splitlines() if not line.lstrip().startswith(("%", "!"))
            )
            ast.parse(cleaned, filename=f"{os.path.basename(path)}#cell_{idx}")
            all_code.append(src)

        joined = "\n".join(all_code)
        assert "detect_gpu_profile" in joined, f"Missing GPU profile detection in {path}"
        assert "cleanup_gpu" in joined, f"Missing GPU cleanup hygiene in {path}"
        assert "run_task_queue" in joined, f"Missing continual task feeder in {path}"
        assert "drive.mount" not in joined, f"Unexpected Google Drive mount found in {path}"
        assert "git" in joined and "pip" in joined, f"Missing non-restarting setup cell in {path}"
        assert "triton_small" not in joined, f"Stale invalid method name found in {path}"
