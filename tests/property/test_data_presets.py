"""Property tests for applying a dataset preset to a DataConfig.

Bug (commit ``fef94c8e``): ``apply_to_config`` assigned
``config.data_source = "hf"`` unconditionally. A caller who chose ``dedup_hf`` /
``dedup_local`` and set ``seen_hashes_path`` had the flavour rewritten to plain
``hf`` the moment they applied a preset, so deduplication silently stopped while
the run looked configured — and the persisted seen-hash file was orphaned.

The property: a preset supplies dataset LOCATION. It may rewrite any non-dedup
source to ``hf``, must preserve a caller's ``dedup_*`` choice, and must not touch
fields outside the four dataset-location fields (``data_source`` included).
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.data.presets import C4_PRESET, DatasetPreset, apply_to_config
from llm.training.core.config import DataConfig

_SOURCES = st.sampled_from(["hf", "local", "dedup_hf", "dedup_local"])


@settings(max_examples=60, deadline=None)
@given(
    source=_SOURCES,
    max_seq_len=st.integers(min_value=1, max_value=2048),
    tokenizer_path=st.one_of(st.none(), st.text(min_size=1, max_size=16)),
)
def test_preset_keeps_the_callers_source_flavour(source: str, max_seq_len: int, tokenizer_path: str | None) -> None:
    config = DataConfig(data_source=source, max_seq_len=max_seq_len, tokenizer_path=tokenizer_path)
    returned = apply_to_config(config, C4_PRESET)

    expected_source = source if source.startswith("dedup_") else "hf"
    assert returned is config, "apply_to_config mutates in place and returns the config"
    assert config.data_source == expected_source, (
        f"a preset turned {source!r} into {config.data_source!r}; dedup_* choices must survive"
    )
    # The preset's four location fields are applied.
    assert config.dataset_name == C4_PRESET.dataset_name
    assert config.dataset_config == C4_PRESET.dataset_config
    assert config.dataset_split == C4_PRESET.dataset_split
    assert config.text_column == C4_PRESET.text_column
    # Unrelated fields are left untouched.
    assert config.max_seq_len == max_seq_len
    assert config.tokenizer_path == tokenizer_path


@settings(max_examples=20, deadline=None)
@given(
    custom=st.builds(
        DatasetPreset,
        dataset_name=st.text(min_size=1, max_size=12),
        dataset_config=st.none(),
        text_column=st.text(min_size=1, max_size=6),
    )
)
def test_any_preset_obeys_the_same_source_rule(custom: DatasetPreset) -> None:
    """The rule belongs to apply_to_config, not to one hard-coded preset."""
    for source in ("hf", "local", "dedup_hf", "dedup_local"):
        config = DataConfig(data_source=source)
        apply_to_config(config, custom)
        assert config.data_source == (source if source.startswith("dedup_") else "hf")
        assert config.dataset_name == custom.dataset_name


def test_apply_to_config_refuses_an_object_without_a_source() -> None:
    with pytest.raises(TypeError, match="data_source"):
        apply_to_config(object(), C4_PRESET)  # type: ignore[arg-type]
