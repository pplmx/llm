"""Property tests for top_p no-op, HF tokenizer path validation, dedup warning, LRU and safe-globals retry.

Bugs (all ``example-guard`` records converted in round 49):

* ``0a28fe82`` — ``sampling_probs`` rejected ``top_p >= 1.0`` even though the
  serving schema documents 1.0 as "no truncation" (the OpenAI client default),
  so every default request 400'd. ``top_p >= 1.0`` is now a no-op filter and
  only ``top_p <= 0`` is rejected.
* ``86d797c7`` — ``TokenizerFactory.from_serving_config`` silently fell back to
  the printable-corpus character tokenizer for ``tokenizer_type='hf'`` with no
  ``tokenizer_path``. It now raises a clear ``ValueError``.
* ``34cabf22`` — ``DedupTextSource`` running with in-memory-only state
  (``write_seen_hashes=False``) silently re-processed records on resume; the
  streaming DataModule now warns at setup.
* ``7c3e24c9`` — ``SlotPrefixCache.get`` used ``dict.get`` without
  ``move_to_end``, so a cache hit never promoted the entry to MRU and LRU
  eviction could drop a recently-used prefix. Hits now promote to the end.
* ``7ff8a32a`` — ``register_framework_safe_globals`` swallowed every import
  failure yet still set ``_SAFE_GLOBALS_REGISTERED = True``, permanently
  pinning a partial allowlist. Failures are now logged loud and the flag is
  only pinned on a clean walk so the next call retries.
"""

from __future__ import annotations

import logging

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=6, deadline=None)
@given(top_p=st.sampled_from([1.0, 1.01, 2.0]))
def test_top_p_at_or_above_one_is_a_noop_filter(top_p: float) -> None:
    """sampling_probs must treat top_p>=1.0 as no filtering, equal to top_p=None."""
    from llm.generation.sampling import sampling_probs

    logits = torch.zeros(8)
    base = sampling_probs(logits, top_p=None)
    got = sampling_probs(logits, top_p=top_p)
    assert torch.equal(got, base), f"top_p={top_p} must behave like top_p=None"


@settings(max_examples=4, deadline=None)
@given(bad=st.sampled_from([0.0, -0.5, -1.0]))
def test_top_p_nonpositive_is_rejected(bad: float) -> None:
    """top_p <= 0 remains invalid and must raise ValueError."""
    from llm.generation.sampling import sampling_probs

    with pytest.raises(ValueError, match="top_p"):
        sampling_probs(torch.zeros(8), top_p=bad)


@settings(max_examples=4, deadline=None)
@given(
    tokenizer_path=st.sampled_from([None, ""]),
)
def test_serving_config_hf_requires_tokenizer_path(tokenizer_path) -> None:
    """from_serving_config with tokenizer_type='hf' and no path must raise ValueError."""
    from llm.runtime.tokenizer_factory import TokenizerFactory
    from llm.serving.config import ServingConfig

    config = ServingConfig(tokenizer_type="hf", tokenizer_path=tokenizer_path)
    with pytest.raises(ValueError, match="tokenizer_path"):
        TokenizerFactory.from_serving_config(config)


@settings(max_examples=2, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(n_lines=st.sampled_from([8, 20]))
def test_streaming_dedup_without_persisted_state_warns(n_lines: int, tmp_path_factory, caplog) -> None:
    """DedupTextSource with write_seen_hashes=False must warn during setup."""
    from llm.data.modules.streaming import StreamingTextDataModule
    from llm.training.core.config import Config
    from tests.support.tokenizers import LineTokenizer

    tmp_path = tmp_path_factory.mktemp("dedup")
    text_file = tmp_path / "corpus.txt"
    text_file.write_text("hello world\n" * n_lines, encoding="utf-8")

    config = Config()
    config.data.data_source = "dedup_local"
    config.data.dataset_path = str(text_file)
    config.data.max_seq_len = 8
    config.data.steps_per_epoch = 2
    config.training.batch_size = 2

    dm = StreamingTextDataModule(config)
    dm._load_tokenizer = lambda: LineTokenizer()  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        dm.setup()
    assert "write_seen_hashes" in caplog.text, "in-memory-only dedup must warn about resume re-processing"


@settings(max_examples=4, deadline=None)
@given(n_prefixes=st.integers(min_value=2, max_value=4))
def test_slot_prefix_cache_get_promotes_to_mru(n_prefixes: int) -> None:
    """A cache hit must promote the entry to MRU so eviction drops the true LRU."""
    from llm.serving.batch_engine import SlotPrefixCache

    cache = SlotPrefixCache(max_prefixes=n_prefixes, min_prefix_len=2)
    keys = [[100 + i, 200 + i] for i in range(n_prefixes)]
    for i, toks in enumerate(keys):
        cache.put(toks, slot=i, prefix_len=len(toks))

    # Access the oldest entry so it becomes MRU.
    assert cache.get(keys[0]) == (0, len(keys[0]))
    # Inserting one new entry must evict keys[1] (now the true LRU), not keys[0].
    cache.put([999, 998], slot=99, prefix_len=2)
    assert cache.get(keys[0]) == (0, len(keys[0])), "recently-accessed prefix was evicted (get did not promote)"
    assert cache.get(keys[1]) is None, "the true least-recently-used prefix must be evicted"


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(broken_index=st.integers(min_value=0, max_value=2))
def test_safe_globals_partial_walk_is_retryable(broken_index: int, caplog) -> None:
    """A broken submodule must log loud, leave the flag unpinned, and a retry must repair."""
    import importlib

    from llm.utils import serialization as ser

    real_import = importlib.import_module
    # Break the first framework import attempt once, then allow the retry.
    state = {"broken": True}
    target_prefix = ["llm.core", "llm.models", "llm.quantization"][broken_index]

    def flaky_import(name: str, *args, **kwargs):
        if state["broken"] and name.startswith(target_prefix):
            state["broken"] = False
            raise ImportError("simulated broken submodule")
        return real_import(name, *args, **kwargs)

    original = importlib.import_module
    original_flag = ser._SAFE_GLOBALS_REGISTERED
    ser._SAFE_GLOBALS_REGISTERED = False
    importlib.import_module = flaky_import  # type: ignore[assignment]
    try:
        with caplog.at_level(logging.WARNING):
            ser.register_framework_safe_globals()
        assert "PARTIAL" in caplog.text, "a failed submodule must be logged loud"
        assert ser._SAFE_GLOBALS_REGISTERED is False, "a partial walk must not pin the flag"

        with caplog.at_level(logging.WARNING):
            ser.register_framework_safe_globals()
        assert ser._SAFE_GLOBALS_REGISTERED is True, "a clean retry must finalise the allowlist"
    finally:
        importlib.import_module = original  # type: ignore[assignment]
        ser._SAFE_GLOBALS_REGISTERED = original_flag
