"""Static structural & Python AST validator for Jupyter/Colab notebooks (.ipynb)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path


def validate_notebook(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{path.name}: invalid JSON ({exc})"]

    if nb.get("nbformat") != 4:
        errors.append(f"{path.name}: expected nbformat == 4, got {nb.get('nbformat')}")
    if not isinstance(nb.get("cells"), list) or len(nb["cells"]) == 0:
        return [f"{path.name}: missing or empty 'cells' list"]

    seen_ids: set[str] = set()
    for i, cell in enumerate(nb["cells"]):
        ctype = cell.get("cell_type")
        if ctype not in ("markdown", "code", "raw"):
            errors.append(f"{path.name}[{i}]: invalid cell_type {ctype!r}")
        cid = cell.get("id")
        if cid:
            if cid in seen_ids:
                errors.append(f"{path.name}[{i}]: duplicate cell id {cid!r}")
            seen_ids.add(cid)
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        if not isinstance(src, str):
            errors.append(f"{path.name}[{i}]: source must be str or list[str]")
            continue
        if ctype == "code":
            # Strip IPython magic/shell lines before AST parsing
            py_lines = []
            for line in src.splitlines():
                stripped = line.lstrip()
                indent = line[: len(line) - len(stripped)]
                if stripped.startswith(("!", "%")):
                    py_lines.append(f"{indent}pass  # magic")
                else:
                    py_lines.append(line)
            try:
                ast.parse("\n".join(py_lines), filename=f"{path.name}#cell_{i}")
            except SyntaxError as exc:
                errors.append(f"{path.name}[{i}]: Python SyntaxError line {exc.lineno}: {exc.msg}")
    return errors


def main() -> None:
    nb_dir = Path("notebooks")
    nbs = sorted(nb_dir.glob("*.ipynb"))
    if not nbs:
        print("No notebooks found.")
        sys.exit(1)
    all_errors = []
    for nb in nbs:
        errs = validate_notebook(nb)
        if errs:
            all_errors.extend(errs)
            print(f"[FAIL] {nb.name}: {len(errs)} error(s)")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"[OK]   {nb.name}")
    if all_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
