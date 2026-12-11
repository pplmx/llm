"""Property tests for ModelFactory kwarg shaping and the engine's optional-dep import.

Bugs:

* commit ``9c4ac772`` (unclassified) — ``ModelFactory.from_config`` gave every
  non-``decoder`` builder the hardcoded MLP kwarg map
  (``hidden_size``/``intermediate_size``/``dropout_p``/``use_glu``). A
  third-party decoder-family plugin (``MODEL_REGISTRY`` is the ``llm.models``
  extension point) therefore failed with an unexpected-keyword ``TypeError``, or
  — with a ``**kwargs`` catch-all — silently built from the wrong fields.
* commit ``819c34ad`` (unclassified) — ``llm.training.core.engine`` imported the
  optional TensorBoard writer at module import time, so ``from
  llm.training.core.engine import TrainingEngine`` raised ``ModuleNotFoundError``
  on a base install (TensorBoard lives behind the ``logging`` extra).
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.models.config import ModelConfig
from llm.runtime.model_factory import MODEL_REGISTRY, ModelFactory

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_CAPTURED: dict[str, dict[str, object]] = {}


def _decoder_shaped_builder(*, vocab_size: int, num_layers: int, num_heads: int, **kwargs: object) -> nn.Module:
    _CAPTURED["decoder"] = {
        "vocab_size": vocab_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "kwargs": kwargs,
    }
    return nn.Identity()


def _mlp_shaped_builder(
    *,
    hidden_size: int,
    intermediate_size: int | None = None,
    dropout_p: float = 0.1,
    use_glu: bool = False,
    **kwargs: object,
) -> nn.Module:
    _CAPTURED["mlp"] = {
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "dropout_p": dropout_p,
        "use_glu": use_glu,
        "kwargs": kwargs,
    }
    return nn.Identity()


@settings(max_examples=20, deadline=None)
@given(
    vocab_size=st.integers(min_value=8, max_value=128),
    hidden_size=st.sampled_from([8, 16, 32]),
)
def test_factory_shapes_kwargs_to_the_registered_builder(vocab_size: int, hidden_size: int) -> None:
    names = {"decoder-shaped": _decoder_shaped_builder, "mlp-shaped": _mlp_shaped_builder}
    try:
        for name, builder in names.items():
            MODEL_REGISTRY.replace(name, builder)
        config = ModelConfig(vocab_size=vocab_size, hidden_size=hidden_size)

        ModelFactory.from_config(config, model_type="decoder-shaped")
        decoder = _CAPTURED["decoder"]
        assert decoder["vocab_size"] == vocab_size
        assert decoder["num_layers"] == config.num_layers
        assert decoder["num_heads"] == config.num_heads

        ModelFactory.from_config(config, model_type="mlp-shaped")
        mlp = _CAPTURED["mlp"]
        assert mlp["hidden_size"] == hidden_size
        assert "vocab_size" not in mlp["kwargs"], "an MLP-shaped builder must not receive decoder fields"
        assert "num_layers" not in mlp["kwargs"]
    finally:
        for name in names:
            MODEL_REGISTRY._entries.pop(name, None)


def test_the_training_engine_imports_without_tensorboard_installed() -> None:
    """The engine is importable on a base install; only the logger needs the extra."""
    script = """
import sys

class _BlockTensorboard:
    def find_spec(self, name, path=None, target=None):
        if name == "tensorboard" or name.startswith("tensorboard."):
            raise ImportError("tensorboard deliberately blocked by the test")
        return None

sys.meta_path.insert(0, _BlockTensorboard())
from llm.training.core.engine import TrainingEngine

assert TrainingEngine is not None
print("engine-imported")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT), env.get("PYTHONPATH", "")])
    completed = subprocess.run(  # noqa: S603 - fixed argv, repo-local interpreter
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, f"importing the engine failed without tensorboard:\n{completed.stderr[-1500:]}"
    assert "engine-imported" in completed.stdout
