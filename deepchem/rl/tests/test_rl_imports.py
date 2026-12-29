"""Tests for optional imports in the reinforcement learning package."""
import builtins
import runpy
from pathlib import Path
from unittest import mock

import pytest

RL_INIT = Path(__file__).parents[1] / "__init__.py"


def _run_rl_init_with_import_error(module_name):
    original_import = builtins.__import__

    def import_with_missing_dependency(name, *args, **kwargs):
        if name == "deepchem.rl.a2c":
            raise ModuleNotFoundError("No module named '%s'" % module_name,
                                      name=module_name)
        return original_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__",
                    side_effect=import_with_missing_dependency):
        return runpy.run_path(str(RL_INIT))


def test_rl_import_skips_tensorflow_when_unavailable():
    namespace = _run_rl_init_with_import_error("tensorflow")
    assert "A2C" not in namespace
    assert "PPO" not in namespace


def test_rl_import_propagates_unrelated_missing_dependency():
    with pytest.raises(ModuleNotFoundError,
                       match="deepchem.rl.internal_dependency"):
        _run_rl_init_with_import_error("deepchem.rl.internal_dependency")
