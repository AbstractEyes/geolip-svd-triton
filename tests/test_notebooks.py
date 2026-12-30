"""Validate Colab notebooks JSON schema, nbformat, Python syntax, and GPU cleanup hygiene."""

import ast
import glob
import json
import os


def test_colab_notebooks_valid_json_and_python_syntax():
    nb_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "notebooks")
    nb_paths = sorted(glob.glob(os.path.join(nb_dir, "*.ipynb")))
    assert len(nb_paths) >= 4, f"Expected >= 4 notebooks, found {nb_paths}"

    for path in nb_paths:
        with open(path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        assert nb["nbformat"] == 4
        assert "cells" in nb and len(nb["cells"]) >= 4

        all_code = []
        imported_roots = set()
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            # Strip IPython line magics/shell escapes before AST parsing
            cleaned = "\n".join(
                line for line in src.splitlines() if not line.lstrip().startswith(("%", "!"))
            )
            tree = ast.parse(cleaned, filename=f"{os.path.basename(path)}#cell_{idx}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported_roots.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_roots.add(node.module.split(".")[0])
            all_code.append(src)

        joined = "\n".join(all_code)
        assert "drive.mount" not in joined, f"Unexpected Google Drive mount found in {path}"
        assert "git" in joined and "pip" in joined, f"Missing setup cell in {path}"
        assert "triton_small" not in joined, f"Stale invalid method name found in {path}"
        bname = os.path.basename(path)
        if bname == "00_colab_worker.ipynb":
            assert "geolip_svd_triton.task_runner" in joined
            assert "torch" not in imported_roots, "Parent worker notebook must not import torch!"
        elif bname == "03_prime_geom_optim_lab.ipynb":
            assert "geolip_svd_triton.prime_geom_bench" in joined
            assert "torch" not in imported_roots, "Parent worker notebook must not import torch!"
        else:
            assert "detect_gpu_profile" in joined, f"Missing GPU profile detection in {path}"
            assert "cleanup_gpu" in joined, f"Missing GPU cleanup hygiene in {path}"
            assert "run_task_queue" in joined, f"Missing continual task feeder in {path}"
