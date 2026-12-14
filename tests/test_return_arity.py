"""Static check that tuple unpacking matches what the callee returns.

Companion to test_call_signatures.py, and it exists for the other half of the
same mistake. When `tgt_test` was added to prepare_datasets the returned tuple
grew from four datasets to five, but the two callers in pipeline.py still wrote

    src_train_dataset, src_val_dataset, _, _ = datasets

which raises ValueError once the TypeError that test_call_signatures catches is
out of the way. Supplying the argument alone would have moved the failure, not
removed it.

The check is purely syntactic, so like its companion it needs none of the
training stack and cannot be skipped for a missing dependency. It compares
unpacks against same-named functions defined in the repo, and handles the
two-step shape the pipeline uses -- a name bound from a call, unpacked later.

Run with:
    pytest tests/ -v
"""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"


def _python_files() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def _returned_arities() -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Map every repo function to the arity of the tuple it returns.

    `outer` is the arity of the returned tuple itself; `inner` the arity of its
    first element when that is also a tuple, which is the shape
    prepare_datasets uses -- (datasets, scaling_stats).
    """
    outer: dict[str, set[int]] = defaultdict(set)
    inner: dict[str, set[int]] = defaultdict(set)
    for path in _python_files():
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if not isinstance(node, ast.Return):
                    continue
                if not isinstance(node.value, ast.Tuple):
                    continue
                elts = node.value.elts
                outer[fn.name].add(len(elts))
                if elts and isinstance(elts[0], ast.Tuple):
                    inner[fn.name].add(len(elts[0].elts))
    return outer, inner


def _callee_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _starred(target: ast.Tuple) -> bool:
    return any(isinstance(e, ast.Starred) for e in target.elts)


def test_tuple_unpacking_matches_the_returned_arity() -> None:
    outer, inner = _returned_arities()
    problems: list[str] = []

    for path in _python_files():
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue

            # variable -> the call whose first element it holds
            bound: dict[str, str] = {}

            for stmt in ast.walk(fn):
                if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                    continue
                target = stmt.targets[0]
                if not isinstance(target, ast.Tuple) or _starred(target):
                    continue

                if isinstance(stmt.value, ast.Call):
                    name = _callee_name(stmt.value)
                    if name in outer and len(target.elts) not in outer[name]:
                        expected = "/".join(str(n) for n in sorted(outer[name]))
                        problems.append(
                            f"{path.relative_to(REPO)}:{stmt.lineno} unpacks "
                            f"{len(target.elts)} from {name}(), which returns {expected}"
                        )
                    if name in inner and isinstance(target.elts[0], ast.Name):
                        bound[target.elts[0].id] = name

                elif isinstance(stmt.value, ast.Name) and stmt.value.id in bound:
                    name = bound[stmt.value.id]
                    if len(target.elts) not in inner[name]:
                        expected = "/".join(str(n) for n in sorted(inner[name]))
                        problems.append(
                            f"{path.relative_to(REPO)}:{stmt.lineno} unpacks "
                            f"{len(target.elts)} from {stmt.value.id}, the first "
                            f"element of {name}(), which has {expected}"
                        )

    assert not problems, "tuple unpacking disagrees with the callee:\n  " + "\n  ".join(
        problems
    )
