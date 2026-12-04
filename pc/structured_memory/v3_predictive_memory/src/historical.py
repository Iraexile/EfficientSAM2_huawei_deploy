"""Load the validated MVP02 implementation under a non-conflicting package name."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
MVP02 = ROOT / "pc/structured_memory/v3_layer_sensitivity"
MVP02_SRC = MVP02 / "src"


def load_mvp02_package():
    name = "v3_mvp02_historical_src"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, MVP02_SRC / "__init__.py", submodule_search_locations=[str(MVP02_SRC)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MVP02 source package from {MVP02_SRC}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


load_mvp02_package()
