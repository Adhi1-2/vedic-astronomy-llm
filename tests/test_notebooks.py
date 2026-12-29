"""Validate all Jupyter/Colab notebooks for nbformat v4 structure and Python AST syntax."""

from pathlib import Path

from scripts.validate_notebooks import validate_notebook


def test_all_notebooks_are_valid():
    nb_dir = Path(__file__).resolve().parents[1] / "notebooks"
    nbs = sorted(nb_dir.glob("*.ipynb"))
    assert len(nbs) == 3
    for nb in nbs:
        errs = validate_notebook(nb)
        assert errs == [], f"Errors in {nb.name}: {errs}"
