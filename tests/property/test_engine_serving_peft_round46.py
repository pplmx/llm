"""Property tests for EarlyStopping epoch commit, serving slot release/bounds and PEFT merge/root wrappers.

Bugs (all ``example-guard`` records converted in round 46):

* ``29aaa217`` — the engine checked ``should_stop_training`` before the epoch
  was committed (scheduler step, checkpoint save, on_epoch_end), so
  EarlyStopping left a full extra epoch to run and a stop raised during
  validation dropped the checkpoint for the stopping epoch.
* ``6e41db85`` — a request terminated by a stop-sequence match finished inside
  ``_emit_tokens`` (outside a step), so its KV slot, prefix-cache entry and
  paged blocks were never released; once the pool emptied every allocate()
  raised. The two stop_hit paths now release them under the step lock.
* ``14206a44`` — ``ContinuousBatchingEngine.add_request`` did not validate
  prompt + max_new_tokens against the context window, letting the model index
  past its positional-encoding table.
* ``b02e0cba`` — LoRA merge while the adapter is disabled folded the
  already-zero scaling into the base; and ``disable_peft``/``enable_peft``
  could desynchronise the merge/disable snapshots. Merge is now a no-op while
  disabled, and enable refuses merged layers.
* ``b02e0cba`` — PEFT appliers run on a root ``nn.Linear`` nested the wrapper
  under an empty attribute name and returned the unadapted base; they now
  return a standalone wrapper.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.core.peft import apply_peft, disable_peft, enable_peft, merge_peft, unmerge_peft


class _MockTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 99
        self.pad_token_id = 0

    def encode(self, text: str) -> list[int]:
        return list(range(1, len(text) + 1))

    def decode(self, ids) -> str:
        return " ".join(map(str, ids))


@settings(max_examples=4, deadline=None)
@given(log_dir=st.sampled_from(["runs", "out/logs", "nested/run"]))
def test_tensorboard_logger_degrades_when_tensorboard_missing(log_dir: str) -> None:
    """A missing optional tensorboard must degrade to no-op with a warning, not abort training."""
    from unittest.mock import MagicMock, patch

    from llm.training.core.callbacks import TensorBoardLogger

    cb = TensorBoardLogger(log_dir=log_dir)
    engine = MagicMock()
    engine.rank = 0
    engine.logger = MagicMock()
    cb.set_engine(engine)

    def _boom(_log_path):
        raise ImportError("tensorboard is an optional training dependency.")

    with patch.object(TensorBoardLogger, "_make_writer", staticmethod(_boom)):
        cb.on_train_start()  # must NOT raise

    assert cb.writer is None, "writer must stay unset when tensorboard is unavailable"
    assert engine.logger.warning.called, "the degradation must be announced, not silent"
    cb.on_epoch_end(0, {"avg_loss": 1.0})
    cb.on_train_end()


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(prompt_len=st.sampled_from([4, 8, 12]))
def test_add_request_rejects_over_context_generation(prompt_len: int, tiny_model, device) -> None:
    """A prompt + max_new_tokens beyond the context window must raise ValueError at add_request."""
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.schemas import GenerationRequest

    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=_MockTokenizer(),
        max_batch_size=2,
        device=str(device),
        max_seq_len=16,
    )
    remaining = 16 - prompt_len
    _ = remaining
    with __import__("pytest").raises(ValueError, match=r"model's context window"):
        engine.add_request(GenerationRequest(prompt="x" * prompt_len, max_new_tokens=17 - prompt_len))


@settings(max_examples=4, deadline=None)
@given(prefix_len=st.sampled_from([2, 3, 5]), hidden=st.sampled_from([1, 2]))
def test_folded_prefix_tuning_yields_no_parameters(prefix_len: int, hidden: int) -> None:
    """A folded PrefixTuning wrapper must yield no trainable prefix params."""
    from llm.core.attn.mha import MultiHeadAttention
    from llm.core.prefix_tuning import PrefixTuningAttention, fold_reparameterization, get_prefix_parameters

    attn = PrefixTuningAttention(
        MultiHeadAttention(hidden_size=16, num_heads=2),
        prefix_len=prefix_len,
        reparam_hidden=8 * hidden,
    )
    assert len(list(get_prefix_parameters(attn))) == 5, "unfolded wrapper yields 5 params"

    fold_reparameterization(attn)
    assert not hasattr(attn, "prefix_small")
    assert list(get_prefix_parameters(attn)) == [], (
        "folded wrappers (buffer-only) must yield no trainable prefix params"
    )


@settings(max_examples=4, deadline=None)
@given(head_size=st.sampled_from([4, 8, 16]))
def test_mla_attention_scale_is_inverse_sqrt_head_dim(head_size: int) -> None:
    """MLA attention scale must be 1/sqrt(head_dim), not sqrt(head_dim)."""
    import math

    from llm.core.attn.mla import MultiLatentAttention

    attn = MultiLatentAttention(hidden_size=head_size * 2, num_heads=2)
    assert attn.head_dim == head_size
    assert math.isclose(attn.scale, 1 / math.sqrt(head_size), rel_tol=1e-12, abs_tol=1e-12)


class _TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16, bias=True)
        self.fc2 = nn.Linear(16, 8, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


@settings(max_examples=4, deadline=None)
@given(seed=st.integers(min_value=0, max_value=3))
def test_lora_merge_while_disabled_is_noop_and_round_trips(seed: int) -> None:
    """merge while disabled must not fold anything; unmerge/enable restores the adapter."""
    torch.manual_seed(seed)
    model = _TinyMLP()
    model.eval()
    x = torch.randn(2, 8)
    with torch.no_grad():
        baseline = model(x).clone()

    apply_peft(model, "lora", rank=4, alpha=8.0)
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data.normal_(0, 0.05)
    with torch.no_grad():
        adapted = model(x).clone()
    disable_peft(model, "lora")
    with torch.no_grad():
        disabled = model(x).clone()
    assert torch.allclose(disabled, baseline, atol=1e-4), "disable must give back the base output"
    assert not torch.allclose(adapted, disabled, atol=1e-4), "adapter must have changed the output"

    # Merge while disabled must be a no-op; then unmerge and enable restore the adapter.
    from llm.core.lora import LoRALinear

    weights_before_merge = {
        name: param.detach().clone() for name, param in model.named_parameters() if ".base_layer." in name
    }
    merge_peft(model, "lora")
    for m in model.modules():
        if isinstance(m, LoRALinear):
            assert m._merged_scaling is None, "merge while disabled must not record a merged snapshot"
            assert m._original_scaling is not None, "merge while disabled must keep the disable snapshot"
    for name, param in model.named_parameters():
        if name in weights_before_merge:
            assert torch.equal(param, weights_before_merge[name]), "merge while disabled must not touch base weights"
    with torch.no_grad():
        still_disabled = model(x).clone()
    assert torch.allclose(still_disabled, baseline, atol=1e-4), "merge must not activate a disabled adapter"
    unmerge_peft(model, "lora")
    enable_peft(model, "lora")
    with torch.no_grad():
        restored = model(x).clone()
    assert torch.allclose(restored, adapted, atol=1e-4), "unmerge + enable must restore the adapter output"


@settings(max_examples=4, deadline=None)
@given(method=st.sampled_from(["lora", "ia3", "adapter"]))
def test_apply_peft_on_root_linear_returns_standalone_wrapper(method: str) -> None:
    """Applying PEFT to a root nn.Linear must return a usable standalone wrapper, not nest under ''."""
    base = nn.Linear(8, 8)
    kwargs = {"rank": 2, "alpha": 4.0} if method == "lora" else {}
    adapted = apply_peft(base, method, **kwargs)

    assert adapted is not base
    assert isinstance(adapted, nn.Module)
    assert not any(name == "" for name, _ in base.named_children())
    assert adapted(torch.randn(2, 8)).shape == (2, 8)
    if method == "lora":
        assert "lora_A" in adapted.state_dict()
    else:
        assert any(k.startswith("base_layer.") for k in adapted.state_dict())
