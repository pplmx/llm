"""GGUF load-back milestone: export → load_gguf_model round-trips.

The exporter was write-only: a GGUF file could not be read back into a
usable model. Now ``export_to_gguf(..., model_config=config.model_dump())``
persists the full architecture config as ``general.llm_model_config`` and
:func:`llm.export.gguf.loader.load_gguf_model` rebuilds the exact model
from it. These tests pin the round trip:

- F32 exports restore the state dict bit-exactly;
- F16 / block-quantized exports restore within the quantizer's error;
- a GGUF that is neither a self-export (no config blob) nor a valid llama.cpp
  import (no ``general.architecture`` / ``llama.*`` metadata) is refused with
  a clear error. (Importing genuine third-party llama.cpp files is covered by
  ``test_gguf_foreign_import.py``.)
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from llm.export.gguf import GGUFReader, GGUFWriter, export_to_gguf, load_gguf_model
from llm.export.gguf.spec import GGUFError
from llm.runtime.bootstrap import ensure_builtins_registered
from llm.runtime.model_factory import ModelFactory
from llm.training.core.config import ModelConfig


@pytest.fixture
def roundtrip_config() -> ModelConfig:
    """Tiny decoder config — small enough to export/load fast."""
    return ModelConfig(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=2,
        intermediate_size=32,
        max_seq_len=16,
        use_rope=True,
        norm_first=True,
        qkv_bias=False,
        mlp_bias=False,
        lm_head_bias=False,
    )


def _build_model(cfg: ModelConfig) -> torch.nn.Module:
    ensure_builtins_registered()
    return ModelFactory.from_config(cfg)


def _state_dict_tensors(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu() for k, v in state.items()}


def test_roundtrip_f32_is_exact(roundtrip_config, tmp_path):
    torch.manual_seed(0)
    model = _build_model(roundtrip_config).eval()
    path = export_to_gguf(
        model,
        tmp_path / "f32.gguf",
        quantize="f32",
        model_config=roundtrip_config.model_dump(),
    )

    restored = load_gguf_model(path)

    assert isinstance(restored, torch.nn.Module)
    original = _state_dict_tensors(model.state_dict())
    recovered = _state_dict_tensors(restored.state_dict())
    assert set(original) == set(recovered)
    for name in original:
        assert torch.equal(original[name], recovered[name]), (
            f"{name} drifted ({float((original[name] - recovered[name]).abs().max()):.2e})"
        )


def test_roundtrip_f16_within_quantizer_error(roundtrip_config, tmp_path):
    torch.manual_seed(1)
    model = _build_model(roundtrip_config).eval()
    path = export_to_gguf(
        model,
        tmp_path / "f16.gguf",
        quantize="f16",
        model_config=roundtrip_config.model_dump(),
    )

    restored = load_gguf_model(path)
    original = _state_dict_tensors(model.state_dict())
    recovered = _state_dict_tensors(restored.state_dict())

    for name in original:
        max_abs = float(original[name].abs().max())
        # fp16 relative rounding ~2^-11 plus a tolerance for accumulation.
        bound = max(1e-4, max_abs * (2**-10) + 1e-6)
        assert float((original[name] - recovered[name]).abs().max()) <= bound, name


def test_roundtrip_preserves_nondefault_norm_eps(roundtrip_config, tmp_path):
    """Regression for a model with a non-default norm eps (e.g.
    Qwen2's 1e-6) must round-trip through a self-export. ModelConfig has no
    norm_eps field, so the exporter persists the model's LIVE eps separately
    and the loader threads it back — before the fix the rebuilt model silently
    fell back to the 1e-5 default and RMS-normalized with the wrong scale."""
    torch.manual_seed(4)
    model = ModelFactory.from_config(roundtrip_config, norm_eps=1e-6).eval()
    path = export_to_gguf(
        model,
        tmp_path / "eps.gguf",
        quantize="f32",
        model_config=roundtrip_config.model_dump(),
    )

    reader = GGUFReader(path)
    assert reader.metadata.get("general.llm_norm_eps") == pytest.approx(1e-6)

    restored = load_gguf_model(path)
    # The rebuilt model's pre-norm carries the persisted eps — a 1e-5 fallback
    # here means the roundtrip silently lost it.
    assert float(restored.transformer_blocks[0].norm1.eps) == pytest.approx(1e-6)


def test_roundtrip_q8_within_quantizer_error(roundtrip_config, tmp_path):
    torch.manual_seed(2)
    model = _build_model(roundtrip_config).eval()
    path = export_to_gguf(
        model,
        tmp_path / "q8.gguf",
        quantize="q8_0",
        model_config=roundtrip_config.model_dump(),
    )

    restored = load_gguf_model(path)
    original = _state_dict_tensors(model.state_dict())
    recovered = _state_dict_tensors(restored.state_dict())

    for name in original:
        if recovered[name].shape[-1] == 1 and name != "lm_head.weight":
            # scalar-ish rows quantize coarse; give the block error bound
            max_abs = float(original[name].abs().max())
            bound = max(1e-3, max_abs / 254.0 + max_abs / 2048.0 + 1e-4)
        else:
            max_abs = float(original[name].abs().max())
            bound = max(1e-3, max_abs * (2**-11) * 4 + max_abs / 254.0 + 1e-4)
        assert float((original[name] - recovered[name]).abs().max()) <= bound, name


def test_restored_model_forward_runs_and_matches(roundtrip_config, tmp_path):
    torch.manual_seed(3)
    model = _build_model(roundtrip_config).eval()
    path = export_to_gguf(
        model,
        tmp_path / "f32.gguf",
        quantize="f32",
        model_config=roundtrip_config.model_dump(),
    )

    restored = load_gguf_model(path)

    ids = torch.randint(0, roundtrip_config.vocab_size, (1, 8))
    with torch.no_grad():
        a = model(ids)
        b = restored(ids)
    if isinstance(a, tuple):
        a = a[0]
    if isinstance(b, tuple):
        b = b[0]
    assert a.shape == b.shape
    assert torch.equal(a, b), "restored model output differs from the original"


def test_config_persisted_in_metadata(roundtrip_config, tmp_path):
    model = _build_model(roundtrip_config).eval()
    path = export_to_gguf(
        model,
        tmp_path / "meta.gguf",
        quantize="f32",
        model_config=roundtrip_config.model_dump(),
    )
    reader = GGUFReader(path)
    blob = reader.metadata.get("general.llm_model_config")
    assert isinstance(blob, str)
    cfg = ModelConfig.model_validate(json.loads(blob))
    assert cfg.hidden_size == roundtrip_config.hidden_size
    assert cfg.num_layers == roundtrip_config.num_layers
    assert cfg.use_rope == roundtrip_config.use_rope
    assert cfg.qkv_bias == roundtrip_config.qkv_bias


def test_unparseable_foreign_file_is_refused(tmp_path):
    """Neither a self-export nor a valid llama.cpp import → clear refusal.

    This file claims ``general.architecture`` but carries none of the
    required ``llama.*`` metadata, so the import path cannot rebuild a
    config and must refuse (rather than guess).
    """
    writer = GGUFWriter(tmp_path / "foreign.gguf")
    writer.add_metadata("general.architecture", "llama")
    writer.add_tensor("some.weight", np.ones((4, 4), dtype=np.float32), ggml_type="f32")
    path = writer.write()

    with pytest.raises(GGUFError, match=r"missing required llama\.cpp metadata"):
        load_gguf_model(path)


def test_bad_config_json_is_refused(tmp_path):
    writer = GGUFWriter(tmp_path / "badcfg.gguf")
    writer.add_metadata("general.llm_model_config", "{not json")
    writer.add_tensor("some.weight", np.ones((4, 4), dtype=np.float32), ggml_type="f32")
    path = writer.write()

    with pytest.raises(GGUFError, match="invalid 'general\\.llm_model_config'"):
        load_gguf_model(path)


def test_writer_fsyncs_before_rename(tmp_path, monkeypatch):
    """Regression: ``write()`` must fsync the temp
    file's bytes BEFORE the rename, so a crash right after ``write()`` returns
    can never leave the final name pointing at an un-flushed or partial inode.

    The file-fsync-before-rename guarantee is the load-bearing invariant on
    EVERY platform. On POSIX the writer additionally fsyncs (and we also
    assert) the parent DIRECTORY — a rename is a directory-metadata operation.
    On Windows that extra step cannot apply: Python's ``os.open`` cannot open
    a directory handle (msvcrt's ``_wopen`` refuses directories; it would need
    ``CreateFileW`` with ``FILE_FLAG_BACKUP_SEMANTICS``, which ``os.open``
    never sets), so ``os.fsync`` of a directory is unsupported there. Windows
    instead gets rename durability from the NTFS journal, so the directory
    fsync — and its assertion — is scoped to POSIX accordingly. The old code
    renamed with no fsync at all — this test fails when os.fsync is never
    called."""
    import os
    import sys

    fsync_calls: list = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1])

    writer = GGUFWriter(tmp_path / "out.gguf")
    writer.add_tensor("some.weight", np.ones((4, 4), dtype=np.float32), ggml_type="f32")
    path = writer.write()

    assert path.exists()
    # The temp FILE must be fsynced before the rename on ALL platforms.
    assert len(fsync_calls) >= 1, "the temp file must be fsynced before the rename"
    if sys.platform != "win32":
        # POSIX hardening: fsync the parent directory too, since the rename
        # lands there. (Windows can't fsync a directory — see docstring.)
        assert len(fsync_calls) >= 2, "expected fsync on the temp file AND its directory (POSIX)"


def test_export_without_model_config_cannot_be_self_loaded(roundtrip_config, tmp_path):
    """The export→load path requires ``model_config``; the failure must say so.

    Without it the file carries ``general.architecture: "llm"`` and nothing else
    the loader can rebuild from, while the architecture map only knows the
    llama.cpp family. The resulting message ("unsupported GGUF architecture
    'llm'") reads like "this model is unsupported" when the real cause is "this
    file was not exported for read-back" — which is easy to act on and the other
    reading is not.
    """
    torch.manual_seed(0)
    model = _build_model(roundtrip_config).eval()
    path = export_to_gguf(model, tmp_path / "no_config.gguf", quantize="f32")

    with pytest.raises(GGUFError, match="unsupported GGUF architecture"):
        load_gguf_model(path)


def test_export_with_model_config_round_trips_for_every_quant_level(roundtrip_config, tmp_path):
    """Quantization degrades monotonically; F32 stays exact.

    Documents the fidelity ladder the docs promise, so a regression that made
    q4_0 lossless (impossible — the blocks are lossy) or F32 lossy would show up
    as a surprising number rather than passing silently.
    """
    torch.manual_seed(0)
    model = _build_model(roundtrip_config).eval()
    input_ids = torch.randint(0, roundtrip_config.vocab_size, (1, 8))
    with torch.no_grad():
        reference = model(input_ids).clone()

    worst: dict[str, float] = {}
    for quant in ("f32", "q8_0", "q4_0"):
        path = export_to_gguf(
            model,
            tmp_path / f"{quant}.gguf",
            quantize=quant,
            model_config=roundtrip_config.model_dump(),
        )
        restored = load_gguf_model(path).eval()
        with torch.no_grad():
            out = restored(input_ids)
        worst[quant] = (out - reference).abs().max().item()

    assert worst["f32"] < 1e-3, f"f32 round trip should be near-exact, got {worst['f32']:.2e}"
    assert worst["q8_0"] > worst["f32"], "q8_0 should be lossier than f32"
    assert worst["q4_0"] > worst["q8_0"], "q4_0 should be lossier than q8_0"


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("gqa", {"num_kv_heads": 1}),
        ("glu", {"use_glu": True}),
        ("nondefault_rope_theta", {"rope_theta": 500.0}),
        ("glu_and_gqa", {"use_glu": True, "num_kv_heads": 1}),
    ],
)
def test_roundtrip_is_exact_across_architecture_variants(label, overrides, tmp_path):
    """F32 export→load must stay bit-exact for the shapes GGUF names differently.

    The default fixture covers one plain GQA-with-2-kv-heads model. These
    variants exercise the mapping paths that change the TENSOR SET rather than
    just the values: GQA (q/k/v have different widths), GLU (an extra gate
    projection), and a non-default ``rope_theta`` (a config field that must
    survive as metadata, not as weights). A regression in any of them would
    produce a model that loads but computes something else.
    """
    from llm.compat.weight_mapping import convert_gguf_weights  # noqa: F401  (import parity with the loader)

    torch.manual_seed(0)
    config_kwargs = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_layers": 1,
        "num_heads": 2,
        "num_kv_heads": 2,
        "intermediate_size": 32,
        "max_seq_len": 16,
        "use_rope": True,
        "norm_first": True,
        "qkv_bias": False,
        "mlp_bias": False,
        "lm_head_bias": False,
        **overrides,
    }
    config = ModelConfig(**config_kwargs)
    model = _build_model(config).eval()
    path = export_to_gguf(model, tmp_path / f"{label}.gguf", quantize="f32", model_config=config.model_dump())

    restored = load_gguf_model(path).eval()

    # Config fields must survive as METADATA (they are not weights).
    if "rope_theta" in overrides:
        assert restored.rope_theta == overrides["rope_theta"], (
            f"{label}: rope_theta {restored.rope_theta} != {overrides['rope_theta']}"
        )

    input_ids = torch.randint(0, config.vocab_size, (1, 8))
    with torch.no_grad():
        expected = model(input_ids)
        actual = restored(input_ids)
    assert torch.equal(expected, actual), (
        f"{label}: round trip was not bit-exact (max |d|={(expected - actual).abs().max():.2e})"
    )


# --- non-finite weights must be REFUSED, not written ------------------------
#
# A diverged checkpoint carries NaN/Inf weights. Before the guard, one bad value
# travelled one of three ways and all of them were wrong: Q4_K threw "cannot
# convert float NaN to integer" (naming neither the tensor nor the cause), Q5_K
# and Q2_K silently swallowed it, and F32/F16 wrote it straight into the file.
# Measured on a block with a single NaN: Q4_K produced a payload whose 256
# decoded values were ALL NaN.


def test_a_nan_weight_is_refused_with_an_actionable_error():
    """The error must name the tensor type and say what to do."""
    import numpy as np
    import pytest

    from llm.export.gguf.spec import GGUFError
    from llm.export.gguf.writer import _encode_payload

    pytest.importorskip("gguf", reason="the gguf library supplies the type enum")
    from gguf.constants import GGMLQuantizationType

    data = np.ones(256, dtype=np.float32)
    data[7] = np.nan

    with pytest.raises(GGUFError) as excinfo:
        _encode_payload(data, GGMLQuantizationType.Q4_K)

    message = str(excinfo.value)
    assert "Q4_K" in message, "the error should name the target type"
    assert "non-finite" in message
    assert "NaN" in message
    assert "repair" in message.lower(), "the error should say what to do about it"


def test_an_inf_weight_is_refused():
    import numpy as np
    import pytest

    from llm.export.gguf.spec import GGUFError
    from llm.export.gguf.writer import _encode_payload

    pytest.importorskip("gguf", reason="the gguf library supplies the type enum")
    from gguf.constants import GGMLQuantizationType

    data = np.ones(256, dtype=np.float32)
    data[0] = np.inf

    with pytest.raises(GGUFError, match="non-finite"):
        _encode_payload(data, GGMLQuantizationType.Q5_K)


def test_the_guard_covers_the_unquantized_types_too():
    """F32/F16 wrote NaN straight into the file, which is worse than a crash.

    The file is valid, loads, and generates garbage — nothing in the pipeline
    can tell the difference afterwards.
    """
    import numpy as np
    import pytest

    from llm.export.gguf.spec import GGUFError
    from llm.export.gguf.writer import _encode_payload

    pytest.importorskip("gguf", reason="the gguf library supplies the type enum")
    from gguf.constants import GGMLQuantizationType

    bad = np.array([np.nan, 1.0], dtype=np.float32)
    for ttype in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
        with pytest.raises(GGUFError, match="non-finite"):
            _encode_payload(bad, ttype)


def test_finite_weights_are_unaffected():
    """The guard must not reject ordinary data, including zeros and negatives."""
    import numpy as np

    from llm.export.gguf.writer import _encode_payload

    pytest.importorskip("gguf", reason="the gguf library supplies the type enum")
    from gguf.constants import GGMLQuantizationType

    rng = np.random.default_rng(0)
    for ttype in (GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.Q4_K):
        payload = _encode_payload(rng.standard_normal(256).astype(np.float32), ttype)
        assert payload, f"{ttype.name} produced an empty payload"


# --- the file must be readable by llama.cpp's OWN reader -------------------
#
# ``test_roundtrip_f32_is_exact`` verifies fidelity through OUR loader, so a
# shared misunderstanding of the container (header layout, reversed dimensions,
# offsets relative to the wrong base) would survive both halves. This project
# already depends on ``gguf`` (llama.cpp's reference reader) for the k-quant
# cross-checks, so the strongest available oracle is right here.
#
# Note the dimension convention it exposes: GGUF stores dimensions innermost
# first, so a ``(rows, cols)`` tensor arrives as ``[cols, rows]``. That is the
# format's own behaviour — llama.cpp's writer does the same — so it is asserted
# rather than "corrected".


def test_llama_cpp_reader_recovers_the_f32_tensors(roundtrip_config, tmp_path):
    """An F32 export read by ``gguf.GGUFReader`` must match the model exactly."""
    gguf = pytest.importorskip("gguf", reason="gguf-py is llama.cpp's reference reader")

    torch.manual_seed(0)
    model = _build_model(roundtrip_config).eval()
    path = export_to_gguf(model, tmp_path / "foreign.gguf", quantize="f32", model_config=roundtrip_config.model_dump())

    reader = gguf.GGUFReader(str(path))
    state = model.state_dict()
    recovered = {tensor.name: tensor for tensor in reader.tensors}
    assert recovered, "the reference reader found no tensors"

    for name, source in state.items():
        assert name in recovered, f"{name} missing from the reference reader's view"
        # ``t.data`` is already shaped in GGUF's innermost-first order.
        published = np.array(recovered[name].data, dtype=np.float32)
        expected = source.detach().cpu().float().numpy()
        assert published.size == expected.size, f"{name}: {published.size} values vs {expected.size}"
        # Compare flat: the ordering is the format's convention, not a defect.
        assert np.array_equal(published.ravel(), expected.ravel()), (
            f"{name} drifted by {float(np.abs(published.ravel() - expected.ravel()).max()):.2e} "
            "when read through llama.cpp's reader"
        )


def test_gguf_dimensions_are_stored_innermost_first(roundtrip_config, tmp_path):
    """A 2-D tensor arrives transposed — llama.cpp's convention, pinned explicitly.

    Asserting this stops a future "fix" that transposes on the way out to make
    the reader's shape match PyTorch: that would corrupt every consumer that
    follows the format.
    """
    gguf = pytest.importorskip("gguf", reason="gguf-py is llama.cpp's reference reader")

    torch.manual_seed(0)
    model = _build_model(roundtrip_config).eval()
    path = export_to_gguf(model, tmp_path / "dims.gguf", quantize="f32", model_config=roundtrip_config.model_dump())

    reader = gguf.GGUFReader(str(path))
    state = model.state_dict()
    checked = 0
    for tensor in reader.tensors:
        if tensor.name not in state:
            continue
        source = state[tensor.name]
        if source.ndim != 2:
            continue
        assert tuple(tensor.shape) == tuple(reversed(source.shape)), (
            f"{tensor.name}: GGUF reports {tuple(tensor.shape)} for a PyTorch {tuple(source.shape)}; "
            "dimensions are stored innermost first"
        )
        checked += 1

    assert checked > 0, "the test model has no 2-D tensors to check"


# --- the metadata types must be the ones llama.cpp expects -----------------
#
# The format is self-consistent without this: our reader is type-lenient, so
# writing every integer as INT64 round-tripped fine. llama.cpp is not lenient —
# it reads the standard keys through typed accessors that REQUIRE UINT32 and
# throw ``key %s has wrong type %s but expected type %s`` otherwise, and
# gguf-py's own writer emits UINT32 for the same keys. Verifying through
# gguf-py is the external check; our own reader cannot see the difference.


def test_standard_integer_metadata_is_uint32_like_the_reference_writer(roundtrip_config, tmp_path):
    """Cross-check our file's metadata types against gguf-py's writer.

    Both writers are asked to describe the same standard keys; a type that
    differs is one llama.cpp would reject. gguf-py is installed as the format's
    reference implementation, so it is the oracle here rather than a second copy
    of our own assumptions.
    """
    gguf = pytest.importorskip("gguf", reason="gguf-py is the reference implementation")

    from llm.export import export_to_gguf

    torch.manual_seed(0)
    model = _build_model(roundtrip_config).eval()
    ours_path = tmp_path / "ours.gguf"
    export_to_gguf(model, str(ours_path), model_config=roundtrip_config.model_dump())

    ours = gguf.GGUFReader(str(ours_path))
    ours_types = {key: reader.types[0] for key, reader in ours.fields.items()}

    # The integer keys llama.cpp reads through ``uint32_t`` accessors.
    for key in ("general.file_type", "general.quantization_version"):
        assert key in ours_types, f"{key} missing from the export"
        assert ours_types[key] == gguf.GGUFValueType.UINT32, (
            f"{key} is written as {ours_types[key]!r}; llama.cpp requires UINT32 and throws on a mismatch"
        )

    # And the architecture-scoped lengths, which are only present when the
    # exporter emits them.
    for key in ("context_length", "embedding_length", "block_count"):
        full = f"llm.{key}"
        if full in ours_types:
            assert ours_types[full] == gguf.GGUFValueType.UINT32, (
                f"{full} is written as {ours_types[full]!r}; llama.cpp requires UINT32"
            )


def test_our_reader_still_accepts_the_uint32_form(roundtrip_config, tmp_path):
    """Narrowing the written type must not break the self load-back path."""
    from llm.export import export_to_gguf
    from llm.export.gguf.loader import load_gguf_model

    torch.manual_seed(0)
    model = _build_model(roundtrip_config).eval()
    path = tmp_path / "model.gguf"
    export_to_gguf(model, str(path), model_config=roundtrip_config.model_dump())

    reloaded = load_gguf_model(str(path))

    assert reloaded is not None
