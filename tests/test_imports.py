"""Import graph of src/scalemini is acyclic; analysis-side modules never import torch."""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "scalemini"
NO_TORCH = {"config", "flops", "schedule", "fits", "analysis", "grid", "hostinfo"}


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def _graph():
    return {p.stem: _imports(p) for p in PKG.glob("*.py") if p.stem != "__init__"}


def test_acyclic():
    g = _graph()
    local = {k: {m.split(".")[-1] for m in v if m.startswith("scalemini")} for k, v in g.items()}
    state = {}

    def visit(n, stack):
        if state.get(n) == 1:
            raise AssertionError(f"import cycle: {' -> '.join(stack + [n])}")
        if state.get(n) == 2:
            return
        state[n] = 1
        for m in local.get(n, ()):
            visit(m, stack + [n])
        state[n] = 2

    for n in local:
        visit(n, [])


def test_pure_modules_do_not_import_torch():
    for name, mods in _graph().items():
        if name in NO_TORCH:
            assert not any(m == "torch" or m.startswith("torch.") for m in mods), name
