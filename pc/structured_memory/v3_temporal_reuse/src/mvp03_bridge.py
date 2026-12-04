"""Load the frozen MVP03 implementation without package-name collisions."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
MVP03 = HERE.parent / "v3_predictive_memory"


def load_mvp03_package():
    name = "v3_mvp03_src"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, MVP03 / "src" / "__init__.py",
        submodule_search_locations=[str(MVP03 / "src")],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MVP03 source package from {MVP03 / 'src'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


load_mvp03_package()
