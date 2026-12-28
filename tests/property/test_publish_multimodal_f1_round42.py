"""Property tests for strict publishing, multimodal disjoint val split, fusion dims and F1 dependency hints.

Bugs (all ``example-guard`` records converted in round 42):

* ``464594e6`` — ``save_pretrained`` converted weights with ``strict=False``, so
  an MoE model published successfully while ~66% of its parameters vanished.
  Strict conversion now refuses any weight without an HF mapping.
* ``85c0a386`` — ``MultimodalDataModule`` reused the training dataset as the
  validation split. Setup now generates a disjoint held-out validation split.
* ``38e58f26`` — ``val_dataloader`` served ``train_dataset`` instead of the
  disjoint ``val_dataset``. The loader now iterates the validation split.
* ``20071f2f`` — ``MultimodalTask.build_model`` passed no ``modal_dim`` to
  ``ModalityFusion``, so a datamodule whose ``embed_dim`` differed from the
  decoder's hidden size exploded at the first train step. It now threads
  ``data_module.embed_dim``.
* ``8255be5e`` — ``F1Metric`` let a raw ``ModuleNotFoundError`` for sklearn
  escape instead of naming the ``llm[eval]`` install extra. It now raises an
  actionable ImportError.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


def _config(num_samples: int = 32):
    from llm.training.core.config import Config, DistributedConfig, ModelConfig, OptimizationConfig, TrainingConfig

    return Config(
        model=ModelConfig(vocab_size=32, hidden_size=24, num_layers=2, num_heads=2, max_seq_len=24),
        training=TrainingConfig(batch_size=8, epochs=1, num_samples=num_samples),
        optimization=OptimizationConfig(use_compile=False, use_amp=False, num_workers=0),
        distributed=DistributedConfig(parallel_strategy="ddp"),
    )


@settings(max_examples=4, deadline=None)
@given(embed_dim=st.sampled_from([17, 19, 33]))
def test_multimodal_embed_dim_reaches_fusion_projection(embed_dim: int) -> None:
    """MultimodalTask must pass data_module.embed_dim into the fusion projection."""
    from llm.multimodal.data import MultimodalDataModule
    from llm.multimodal.task import MultimodalTask

    cfg = _config()
    module = MultimodalDataModule(cfg, modality="linear", input_dim=8, embed_dim=embed_dim)
    module.setup()
    task = MultimodalTask(cfg, module)
    model = task.build_model()
    assert model.fusion.modal_dim == embed_dim
    assert model.fusion.proj.in_features == embed_dim


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(n_samples=st.integers(min_value=8, max_value=20))
def test_multimodal_validation_split_is_disjoint_from_train(n_samples: int) -> None:
    """Val split must be held out (distinct data), not the training set."""
    from llm.multimodal.data import MultimodalDataModule

    cfg = _config(num_samples=n_samples)
    module = MultimodalDataModule(cfg, modality="linear", input_dim=8)
    module.setup()
    assert module.train_dataset is not module.val_dataset
    train_modal = module.train_dataset.tensors[2]
    val_modal = module.val_dataset.tensors[2]
    for vm in val_modal:
        assert not (vm.unsqueeze(0) == train_modal).all(dim=1).any()


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(n_samples=st.integers(min_value=8, max_value=20))
def test_multimodal_val_dataloader_serves_validation_split(n_samples: int) -> None:
    """val_dataloader must iterate val_dataset, not train_dataset."""
    from llm.multimodal.data import MultimodalDataModule

    cfg = _config(num_samples=n_samples)
    module = MultimodalDataModule(cfg, modality="linear", input_dim=8)
    module.setup()
    loader, _sampler = module.val_dataloader(rank=0, world_size=1)
    batch = next(iter(loader))
    val_modal = module.val_dataset.tensors[2]
    first = batch["modal_embeds"][0]
    matches_val = any(torch.equal(first, vm) for vm in val_modal)
    assert matches_val, "val loader returned a row not from val_dataset"


@settings(max_examples=4, deadline=None)
@given(vocab=st.sampled_from([16, 32]))
def test_save_pretrained_refuses_unmapped_weights(vocab: int) -> None:
    """convert_our_weights(strict=True) must refuse unmapped weights loudly."""
    from llm.compat.weight_mapping import convert_our_weights

    state = {
        "embedding_layer.token_embeddings.weight": torch.zeros(vocab, 4),
        "novel_unknown_module.weight": torch.zeros(4, 4),
    }
    with pytest.raises(ValueError, match="no HuggingFace mapping"):
        convert_our_weights(state, architecture="llama", num_layers=1, strict=True)
    # Non-strict path still returns the mapped subset (backward compat).
    out = convert_our_weights(state, architecture="llama", num_layers=1, strict=False)
    assert len(out) >= 1


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(size=st.integers(min_value=1, max_value=3))
def test_f1_metric_names_eval_extra_when_sklearn_missing(size: int) -> None:
    """A missing sklearn must raise ImportError mentioning the [eval] extra."""
    from llm.evaluation.metrics import F1Metric
    from llm.evaluation.metrics import accuracy as accuracy_module

    real_import = __import__("importlib").import_module

    def _fake_import(name: str, *args, **kwargs):
        if name == "sklearn.metrics" or name.startswith("sklearn"):
            raise ImportError("No module named 'sklearn'")
        return real_import(name, *args, **kwargs)

    preds = ["a"] * size
    refs = ["b"] * size
    with patch.object(accuracy_module, "import_module", _fake_import), pytest.raises(ImportError, match=r"llm\[eval\]"):
        F1Metric().compute(preds, refs)
