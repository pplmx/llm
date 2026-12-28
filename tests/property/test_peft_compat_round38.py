"""Property tests for PEFT safe loads, nested rope_theta, and persisted model flags.

Bugs (all ``example-guard`` records converted in round 38):

* ``990537e8`` — ``load_peft`` unpickled adapter checkpoints with
  ``weights_only=False``, so a hostile file's ``__reduce__`` could execute
  arbitrary code. Loads now use ``weights_only=True`` and refuse unsafe payloads.
* ``abb4ab54`` — ``get_config_mapping`` read ``rope_theta`` only from the
  top-level key, but transformers 5.x nests it under ``rope_parameters``. The
  helper now reads the nested value first, then the flat value, then 10000.
* ``0808884d`` — ``save_pretrained`` did not persist ``use_glu`` and
  ``get_config_mapping`` defaulted it wrong, so default non-GLU models
  round-tripped as GLU. Both directions now preserve the actual flag.
* ``55866cc8`` — ``norm_first`` was not persisted, so a post-LN model rebuilt
  as the pre-LN default across save/load.
* ``d300d464`` — ``pos_encoding_learned`` was not persisted, so a learned-PE
  model silently rebuilt with sinusoidal PE and lost its pos_embedding.
"""

from __future__ import annotations

import pickle

import pytest
import torch
import torch.nn as nn
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


class _Tok:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 8 for c in text] or [1]


@settings(max_examples=4, deadline=None)
@given(flag=st.booleans())
def test_save_pretrained_persists_use_glu(flag: bool) -> None:
    """save_pretrained -> config.json must carry the actual use_glu flag."""
    from llm.compat.hf_publisher import _build_hf_config
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    kwargs = decoder_model_kwargs(
        vocab_size=16,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        max_seq_len=8,
    )
    model = DecoderModel(**kwargs).eval()
    model.transformer_blocks[0].mlp.use_glu = flag
    payload = _build_hf_config(model)
    assert payload["use_glu"] is flag


@settings(max_examples=4, deadline=None)
@given(flag=st.booleans())
def test_save_pretrained_persists_norm_first(flag: bool) -> None:
    """norm_first must survive publisher config round-trip."""
    from llm.compat.hf_publisher import _build_hf_config
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    kwargs = decoder_model_kwargs(
        vocab_size=16,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        max_seq_len=8,
    )
    model = DecoderModel(**kwargs).eval()
    model.norm_first = flag
    payload = _build_hf_config(model)
    assert payload["norm_first"] is flag


@settings(max_examples=4, deadline=None)
@given(flag=st.booleans())
def test_save_pretrained_persists_learned_positional_encoding(flag: bool) -> None:
    """pos_encoding_learned must survive publisher config round-trip."""
    from llm.compat.hf_publisher import _build_hf_config
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    kwargs = decoder_model_kwargs(
        vocab_size=16,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        max_seq_len=8,
    )
    model = DecoderModel(**kwargs).eval()
    model.embedding_layer.positional_encoding.learned = flag
    payload = _build_hf_config(model)
    assert payload["pos_encoding_learned"] is flag


@settings(max_examples=6, deadline=None)
@given(
    nested=st.integers(min_value=100, max_value=1_000_000),
)
def test_rope_theta_reads_nested_rope_parameters(nested: int) -> None:
    """A transformers-5.x nested rope_parameters.rope_theta must win."""
    from llm.compat.weight_mapping import _rope_theta_from

    assert _rope_theta_from({"rope_parameters": {"rope_theta": nested}}) == float(nested)
    assert _rope_theta_from({"rope_theta": 10000.0, "rope_parameters": {"rope_theta": nested}}) == float(nested)
    assert _rope_theta_from({"rope_theta": float(nested)}) == float(nested)
    assert _rope_theta_from({}) == 10000.0


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(flag=st.booleans())
def test_config_mapping_honors_persisted_flags(flag: bool) -> None:
    """get_config_mapping must preserve use_glu/norm_first/pos_encoding_learned."""
    from llm.compat.weight_mapping import get_config_mapping

    hf_config = {"use_glu": flag, "norm_first": flag, "pos_encoding_learned": flag}
    mapped = get_config_mapping(hf_config)
    assert mapped["use_glu"] is flag
    assert mapped["norm_first"] is flag
    assert mapped["pos_encoding_learned"] is flag
    # Absent keys fall back to the documented model defaults.
    defaults = get_config_mapping({})
    assert defaults["use_glu"] is True
    assert defaults["norm_first"] is True
    assert defaults["pos_encoding_learned"] is False


_EVIL_MARKER: list[str] = []


def _evil_touch() -> None:
    _EVIL_MARKER.append("executed")


class _ReduceMarker:
    def __reduce__(self):
        return (_evil_touch, ())


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(seed=st.integers(min_value=0, max_value=3))
def test_load_peft_uses_weights_only_safe_loader(tmp_path, seed: int) -> None:
    """A hostile adapter payload must be refused without executing __reduce__."""
    from llm.core.peft import load_peft

    _EVIL_MARKER.clear()
    payload = {
        "format_version": "1.0",
        "method_name": "lora",
        "peft_kwargs": {},
        "state_dict": {"lora.0": _ReduceMarker()},
    }
    path = tmp_path / f"evil_{seed}.bin"
    with path.open("wb") as fh:
        torch.save(payload, fh)

    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        load_peft(nn.Linear(4, 4), path, "lora")
    assert _EVIL_MARKER == []
