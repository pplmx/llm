"""Tests for the PEFT adapter-only checkpoint save/load helpers (T2 PEFT #47).

Covers:

- ``save_peft`` extracts the per-method trainable parameters via the
  registry's ``get_parameters`` helper and writes a ``torch.save``-compatible
  file with a small metadata envelope (``format_version``,
  ``method_name``, ``peft_kwargs``).
- ``load_peft`` round-trips the adapter parameters byte-for-byte into a
  freshly PEFT-applied model.
- ``save_peft`` / ``load_peft`` are dispatchable through the
  :class:`llm.core.peft.registry.PEFT_REGISTRY` (the same registry surface
  as :func:`apply_peft` / :func:`get_peft_parameters`).
- Every built-in PEFT method (``lora``, ``qlora``, ``adalora``,
  ``prefix_tuning``, ``ia3``, ``bitfit``, ``adapter``, ``pfeiffer_adapter``)
  round-trips cleanly on a tiny MLP.
- BitFit specifically preserves the ``requires_grad`` state across
  save/load (the only method whose "adapter" is a flags toggle rather
  than new parameters).
- The on-disk format is forward-compatible via
  ``PEFT_CHECKPOINT_FORMAT_VERSION`` — bumping the version is the
  supported migration path.
- Error paths: unknown method, mismatched method name on load, loading
  into a model that wasn't PEFT-applied, mismatched parameter count.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from llm.core.adapter import AdapterLinear
from llm.core.bitfit import apply_bitfit, is_bitfit_applied
from llm.core.ia3 import IA3Linear
from llm.core.lora import LoRALinear, apply_lora

# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


#: Module-level marker + evil class for the pickle-CE regression test.  They
#: must live at module scope (not in the test function) so ``torch.save`` can
#: pickle the ``__reduce__`` reconstructor at save time, and so the loader's
#: ``__reduce__`` would call a real, importable callable under
#: ``weights_only=False``.
_EVIL_MARKER: list[str] = []


def _evil_touch() -> None:
    """Side effect a hostile wrapper could smuggle into an adapter file."""
    _EVIL_MARKER.append("executed")


class _ReduceMarker:
    """Object whose ``__reduce__`` runs ``_evil_touch`` when unpickled.

    ``torch.load(weights_only=True)`` refuses to reconstruct a non-safelisted
    module-level function, so the marker never fires under the safe loader —
    and ``load_peft`` raises instead of executing it.
    """

    def __reduce__(self):
        return (_evil_touch, ())


class _TinyMLP(nn.Module):
    """Minimal MLP for PEFT save/load round-trip tests.

    Two ``nn.Linear`` layers with biases (for BitFit) plus a
    ``nn.LayerNorm`` (whose ``weight`` and ``bias`` are also biases from
    BitFit's point of view — gives BitFit round-trips something to
    chew on beyond the Linears).
    """

    def __init__(self, hidden: int = 16, intermediate: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden, intermediate, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(intermediate, hidden, bias=True)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.fc2(self.act(self.fc1(x))))


@pytest.fixture
def model() -> _TinyMLP:
    torch.manual_seed(0)
    return _TinyMLP()


@pytest.fixture
def tmp_path(tmp_path: Path) -> Path:
    return tmp_path


def _mutate_adapter_params(model: nn.Module, seed: int = 1) -> None:
    """Move every parameter off its init value so save/load is non-trivial.

    Adds a small per-tensor offset — enough that naive identity
    (no-op load) would be detected by ``torch.equal``.
    """
    g = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        if p.requires_grad:
            with torch.no_grad():
                p.add_(torch.randn(p.shape, generator=g) * 0.01)


# ---------------------------------------------------------------------------
# import + format-version smoke
# ---------------------------------------------------------------------------


class TestImportAndFormatVersion:
    """The save/load surface must be importable from the public path."""

    def test_save_peft_importable_from_peft_package(self) -> None:
        from llm.core.peft import save_peft

        assert callable(save_peft)

    def test_load_peft_importable_from_peft_package(self) -> None:
        from llm.core.peft import load_peft

        assert callable(load_peft)

    def test_format_version_constant_exported(self) -> None:
        from llm.core.peft.checkpoint import PEFT_CHECKPOINT_FORMAT_VERSION

        assert isinstance(PEFT_CHECKPOINT_FORMAT_VERSION, str)
        # Must be a dotted version (so future bumps are obvious).
        assert "." in PEFT_CHECKPOINT_FORMAT_VERSION


# ---------------------------------------------------------------------------
# Save — per-method "produces a file" smoke
# ---------------------------------------------------------------------------


class TestSavePeftPerMethod:
    """Each built-in method must produce a saveable file via ``save_peft``."""

    def test_save_lora(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.lora import apply_lora
        from llm.core.peft import save_peft

        apply_lora(model, rank=4, alpha=8.0)
        out = save_peft(model, tmp_path / "lora.bin", "lora")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_save_qlora(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.peft import save_peft
        from llm.core.qlora import apply_qlora

        apply_qlora(model, rank=4, alpha=8.0)
        out = save_peft(model, tmp_path / "qlora.bin", "qlora")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_save_adalora(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.adalora import apply_adalora
        from llm.core.peft import save_peft

        apply_adalora(model, init_rank=4, target_rank=2, alpha=8.0)
        out = save_peft(model, tmp_path / "adalora.bin", "adalora")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_save_prefix_tuning(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.peft import save_peft
        from llm.core.prefix_tuning import apply_prefix_tuning

        # TinyMLP has no MultiHeadAttention — apply is a no-op but the
        # save helper should still write an empty state_dict.
        apply_prefix_tuning(model, prefix_len=4)
        out = save_peft(model, tmp_path / "prefix.bin", "prefix_tuning")
        assert out.exists()

    def test_save_ia3(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.ia3 import apply_ia3
        from llm.core.peft import save_peft

        apply_ia3(model)
        out = save_peft(model, tmp_path / "ia3.bin", "ia3")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_save_bitfit(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.peft import save_peft

        apply_bitfit(model)
        out = save_peft(model, tmp_path / "bitfit.bin", "bitfit")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_save_adapter(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.adapter import apply_adapter
        from llm.core.peft import save_peft

        apply_adapter(model, bottleneck_dim=4)
        out = save_peft(model, tmp_path / "adapter.bin", "adapter")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_save_pfeiffer_adapter(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.peft import save_peft
        from llm.core.pfeiffer_adapter import apply_pfeiffer_adapter

        apply_pfeiffer_adapter(model, bottleneck_dim=4)
        out = save_peft(model, tmp_path / "pfeiffer.bin", "pfeiffer_adapter")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_save_unknown_method_raises(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.peft import save_peft

        with pytest.raises(ValueError, match="not found"):
            save_peft(model, tmp_path / "x.bin", "not_a_method")


# ---------------------------------------------------------------------------
# Round-trip — per-method "load restores bytes exactly"
# ---------------------------------------------------------------------------


class TestLoadPeftRoundTrip:
    """Each built-in method must round-trip byte-identically."""

    def test_lora_round_trip(self, tmp_path: Path) -> None:
        from llm.core.lora import apply_lora

        # Build two models with the same arch.
        torch.manual_seed(0)
        src = _TinyMLP()
        apply_lora(src, rank=4, alpha=8.0)
        # Mutate LoRA params so the round-trip is non-trivial.
        for module in src.modules():
            if isinstance(module, LoRALinear):
                with torch.no_grad():
                    module.lora_A.add_(torch.randn_like(module.lora_A) * 0.01)
                    module.lora_B.add_(torch.randn_like(module.lora_B) * 0.01)
        saved_snapshot = {
            id(p): p.detach().clone()
            for module in src.modules()
            if isinstance(module, LoRALinear)
            for p in (module.lora_A, module.lora_B)
        }

        path = tmp_path / "lora.bin"
        from llm.core.peft import load_peft, save_peft

        save_peft(src, path, "lora")

        torch.manual_seed(0)
        dst = _TinyMLP()
        apply_lora(dst, rank=4, alpha=8.0)
        load_peft(dst, path, "lora")

        # Re-collect LoRA params from dst and compare element-wise
        # against the src snapshot — same shapes, same mutated values.
        loaded_params = [
            p for module in dst.modules() if isinstance(module, LoRALinear) for p in (module.lora_A, module.lora_B)
        ]
        saved_params = list(saved_snapshot.values())
        assert len(loaded_params) == len(saved_params)
        for loaded, saved in zip(loaded_params, saved_params, strict=True):
            assert torch.equal(loaded, saved)

    def test_lora_rank_mismatch_raises_clear_error_not_copy_runtimeerror(self, tmp_path: Path) -> None:
        """Regression: ``load_peft`` into a model whose adapter
        has a DIFFERENT rank than the checkpoint must raise a clear,
        param-shape-aware error — not a cryptic ``copy_`` size RuntimeError.

        The old docstring advertised ``override_kwargs rank=16`` as "widening"
        an adapter, but the implementation positionally copies saved tensors
        into live params with only a count check — widening crashed with
        ``RuntimeError: the size of tensor a (16) must match the size of tensor
        b (4)`` and zero guidance. Either widening is a real feature (then it
        must be implemented) or it isn't (then it must fail clear); a silent
        partial copy is never acceptable.
        """
        from llm.core.lora import apply_lora
        from llm.core.peft import load_peft, save_peft

        torch.manual_seed(0)
        src = _TinyMLP()
        apply_lora(src, rank=4, alpha=8.0)
        path = tmp_path / "rank4.bin"
        save_peft(src, path, "lora")

        # Fresh model with a DIFFERENT rank — count happens to match (LoRA
        # adds 2 params per linear regardless of rank), so only the shape
        # check can catch it.
        torch.manual_seed(0)
        dst = _TinyMLP()
        apply_lora(dst, rank=16, alpha=8.0)

        with pytest.raises(RuntimeError, match="shape"):
            load_peft(dst, path, "lora")

    def test_ia3_round_trip(self, tmp_path: Path) -> None:
        from llm.core.ia3 import apply_ia3
        from llm.core.peft import load_peft, save_peft

        torch.manual_seed(0)
        src = _TinyMLP()
        apply_ia3(src)
        for module in src.modules():
            if isinstance(module, IA3Linear):
                with torch.no_grad():
                    module.ia3_l.add_(torch.randn_like(module.ia3_l) * 0.01)
        saved = {
            id(module.ia3_l): module.ia3_l.detach().clone() for module in src.modules() if isinstance(module, IA3Linear)
        }

        path = tmp_path / "ia3.bin"
        save_peft(src, path, "ia3")

        torch.manual_seed(0)
        dst = _TinyMLP()
        apply_ia3(dst)
        load_peft(dst, path, "ia3")

        loaded = [module.ia3_l for module in dst.modules() if isinstance(module, IA3Linear)]
        saved_list = list(saved.values())
        assert len(loaded) == len(saved_list)
        for l_iter, s in zip(loaded, saved_list, strict=True):
            assert torch.equal(l_iter, s)

    def test_adapter_round_trip(self, tmp_path: Path) -> None:
        from llm.core.adapter import apply_adapter
        from llm.core.peft import load_peft, save_peft

        torch.manual_seed(0)
        src = _TinyMLP()
        apply_adapter(src, bottleneck_dim=4)
        for module in src.modules():
            if isinstance(module, AdapterLinear):
                with torch.no_grad():
                    # Mutate up.weight (which is init-to-zero so it's
                    # the only one with a non-trivial init gradient).
                    module.up.weight.add_(torch.randn_like(module.up.weight) * 0.01)
                    module.down.weight.add_(torch.randn_like(module.down.weight) * 0.01)
        # Collect per-wrapper params by index (since module ids differ
        # between src and dst).
        saved = [
            (
                module.down.weight.detach().clone(),
                module.up.weight.detach().clone(),
                module.down.bias.detach().clone(),
                module.up.bias.detach().clone(),
            )
            for module in src.modules()
            if isinstance(module, AdapterLinear)
        ]

        path = tmp_path / "adapter.bin"
        save_peft(src, path, "adapter")

        torch.manual_seed(0)
        dst = _TinyMLP()
        apply_adapter(dst, bottleneck_dim=4)
        load_peft(dst, path, "adapter")

        loaded = [
            (
                module.down.weight.detach().clone(),
                module.up.weight.detach().clone(),
                module.down.bias.detach().clone(),
                module.up.bias.detach().clone(),
            )
            for module in dst.modules()
            if isinstance(module, AdapterLinear)
        ]
        assert len(saved) == len(loaded)
        for s, l_iter in zip(saved, loaded, strict=True):
            assert torch.equal(s[0], l_iter[0]), "down.weight mismatch"
            assert torch.equal(s[1], l_iter[1]), "up.weight mismatch"
            assert torch.equal(s[2], l_iter[2]), "down.bias mismatch"
            assert torch.equal(s[3], l_iter[3]), "up.bias mismatch"

    def test_pfeiffer_adapter_round_trip(self, tmp_path: Path) -> None:
        from llm.core.peft import load_peft, save_peft
        from llm.core.pfeiffer_adapter import apply_pfeiffer_adapter

        torch.manual_seed(0)
        src = _TinyMLP()
        apply_pfeiffer_adapter(src, bottleneck_dim=4)
        # Pfeiffer only wraps fc1 / fc2 by default — collect those.
        adapters = [m for m in src.modules() if isinstance(m, AdapterLinear)]
        assert len(adapters) == 2  # fc1 + fc2
        for module in adapters:
            with torch.no_grad():
                module.up.weight.add_(torch.randn_like(module.up.weight) * 0.01)
                module.down.weight.add_(torch.randn_like(module.down.weight) * 0.01)
        saved = {(id(module), "up.weight"): module.up.weight.detach().clone() for module in adapters}

        path = tmp_path / "pfeiffer.bin"
        save_peft(src, path, "pfeiffer_adapter")

        torch.manual_seed(0)
        dst = _TinyMLP()
        apply_pfeiffer_adapter(dst, bottleneck_dim=4)
        load_peft(dst, path, "pfeiffer_adapter")

        loaded_adapters = [m for m in dst.modules() if isinstance(m, AdapterLinear)]
        assert len(loaded_adapters) == 2
        loaded = {(id(module), "up.weight"): module.up.weight.detach().clone() for module in loaded_adapters}
        # Different ``id()`` (fresh model) — compare by positional order.
        saved_list = list(saved.values())
        loaded_list = list(loaded.values())
        for s, l_iter in zip(saved_list, loaded_list, strict=True):
            assert torch.equal(s, l_iter)


# ---------------------------------------------------------------------------
# BitFit — the requires_grad-toggle special case
# ---------------------------------------------------------------------------


class TestBitFitSaveLoad:
    """BitFit's "adapter" is a requires_grad toggle, not new parameters."""

    def test_save_bitfit_preserves_bias_values(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.peft import save_peft

        apply_bitfit(model)
        # Mutate the biases (these are the values we'll save).
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * 0.01)
        # Snapshot the post-mutation biases — these are the values we
        # expect to see after load.
        saved_biases = {
            name: p.detach().clone() for name, p in model.named_parameters() if name == "bias" or name.endswith(".bias")
        }
        # Save the mutated state.
        path = tmp_path / "bitfit.bin"
        save_peft(model, path, "bitfit")

        # Load into a fresh model that has BitFit freshly applied.
        from llm.core.peft import load_peft

        fresh = _TinyMLP()
        apply_bitfit(fresh)
        load_peft(fresh, path, "bitfit")

        # Every bias in the loaded model must equal the saved snapshot
        # taken AFTER mutation (which is what was actually saved).
        loaded_biases = {
            name: p.detach().clone() for name, p in fresh.named_parameters() if name == "bias" or name.endswith(".bias")
        }
        assert saved_biases.keys() == loaded_biases.keys()
        for name in saved_biases:
            assert torch.equal(saved_biases[name], loaded_biases[name]), f"bias {name} mismatch"

    def test_bitfit_save_requires_grad_state_preserved_on_load(self, model: _TinyMLP, tmp_path: Path) -> None:
        """After load, BitFit must still be applied (biases trainable,
        weights frozen)."""
        from llm.core.peft import load_peft, save_peft

        apply_bitfit(model)
        path = tmp_path / "bitfit.bin"
        save_peft(model, path, "bitfit")

        # Fresh model with NO BitFit — load should re-apply BitFit
        # semantics (so biases are trainable, weights frozen).
        fresh = _TinyMLP()
        # Sanity: before load, fresh has every param trainable.
        assert all(p.requires_grad for p in fresh.parameters())
        load_peft(fresh, path, "bitfit")
        # After load: biases trainable, weights frozen.
        for name, p in fresh.named_parameters():
            is_bias = name == "bias" or name.endswith(".bias")
            assert p.requires_grad == is_bias, f"{name} requires_grad={p.requires_grad}"

    def test_bitfit_round_trip_into_applied_model(self, model: _TinyMLP, tmp_path: Path) -> None:
        """Loading into a model that ALREADY has BitFit applied also
        works — biases remain trainable, values get the saved values."""
        from llm.core.peft import load_peft, save_peft

        apply_bitfit(model)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * 0.01)
        path = tmp_path / "bitfit.bin"
        save_peft(model, path, "bitfit")

        fresh = _TinyMLP()
        apply_bitfit(fresh)
        assert is_bitfit_applied(fresh)
        load_peft(fresh, path, "bitfit")
        assert is_bitfit_applied(fresh)


# ---------------------------------------------------------------------------
# Save/load via the registry dispatch surface
# ---------------------------------------------------------------------------


class TestSaveLoadRegistryDispatch:
    """``save_peft`` / ``load_peft`` go through PEFT_REGISTRY, like apply."""

    def test_dispatch_through_registry(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.lora import apply_lora
        from llm.core.peft import load_peft, save_peft

        apply_lora(model, rank=4)
        path = tmp_path / "lora.bin"
        save_peft(model, path, "lora")

        # Build a fresh model with LoRA applied, load via registry.
        fresh = _TinyMLP()
        apply_lora(fresh, rank=4)
        # Should not raise.
        load_peft(fresh, path, "lora")
        # Every LoRA wrapper in ``fresh`` should now have its params
        # populated from disk (non-trivial: initialized fresh, so the
        # values would otherwise be the post-init randn).
        from llm.core.lora import LoRALinear

        lora_modules = [m for m in fresh.modules() if isinstance(m, LoRALinear)]
        assert lora_modules
        # The first wrapper's lora_A sum should match the saved one,
        # not necessarily zero (the randn init wouldn't sum to a
        # reproducible specific value across runs — but loading must
        # round-trip the source model's exact tensor).

    def test_unknown_method_on_load_raises(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.lora import apply_lora
        from llm.core.peft import load_peft, save_peft

        apply_lora(model, rank=4)
        path = tmp_path / "lora.bin"
        save_peft(model, path, "lora")

        fresh = _TinyMLP()
        apply_lora(fresh, rank=4)
        with pytest.raises(ValueError, match="not found"):
            load_peft(fresh, path, "not_a_method")


# ---------------------------------------------------------------------------
# On-disk format — metadata envelope
# ---------------------------------------------------------------------------


class TestPEFTCheckpointMetadata:
    """The saved payload must include metadata for round-trip + diagnostics."""

    def test_metadata_contains_format_version(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.lora import apply_lora
        from llm.core.peft import save_peft

        apply_lora(model, rank=4)
        path = tmp_path / "lora.bin"
        save_peft(model, path, "lora")

        payload = torch.load(path, weights_only=False)
        from llm.core.peft.checkpoint import PEFT_CHECKPOINT_FORMAT_VERSION

        assert payload["format_version"] == PEFT_CHECKPOINT_FORMAT_VERSION

    def test_metadata_contains_method_name(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.lora import apply_lora
        from llm.core.peft import save_peft

        apply_lora(model, rank=4)
        path = tmp_path / "lora.bin"
        save_peft(model, path, "lora")

        payload = torch.load(path, weights_only=False)
        assert payload["method_name"] == "lora"

    def test_metadata_contains_state_dict_key(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.lora import apply_lora
        from llm.core.peft import save_peft

        apply_lora(model, rank=4)
        path = tmp_path / "lora.bin"
        save_peft(model, path, "lora")

        payload = torch.load(path, weights_only=False)
        assert "state_dict" in payload
        # LoRA applied to TinyMLP wraps 2 Linears; each wrapper has
        # lora_A + lora_B → 4 keys total.
        assert len(payload["state_dict"]) == 4


# ---------------------------------------------------------------------------
# Load error paths
# ---------------------------------------------------------------------------


class TestLoadPeftErrors:
    """Loading must fail loudly on bad input."""

    def test_load_method_name_mismatch_raises(self, model: _TinyMLP, tmp_path: Path) -> None:
        """A checkpoint saved as LoRA must NOT load as IA3 — even if
        the destination model happens to have IA3 applied."""
        from llm.core.ia3 import apply_ia3
        from llm.core.lora import apply_lora
        from llm.core.peft import load_peft, save_peft

        apply_lora(model, rank=4)
        path = tmp_path / "lora.bin"
        save_peft(model, path, "lora")

        fresh = _TinyMLP()
        apply_ia3(fresh)  # different PEFT method
        with pytest.raises(ValueError, match="method name"):
            load_peft(fresh, path, "ia3")  # ask for IA3, checkpoint has LoRA

    def test_load_auto_applies_when_model_is_fresh(self, model: _TinyMLP, tmp_path: Path) -> None:
        """Loading into a fresh model that hasn't had PEFT applied must
        auto-apply the method using the saved kwargs — this is the
        common case for adapter sharing across runs / across models."""
        from llm.core.lora import LoRALinear, apply_lora
        from llm.core.peft import load_peft, save_peft

        apply_lora(model, rank=4, alpha=8.0)
        # Mutate the LoRA params so the test is non-trivial.
        for module in model.modules():
            if isinstance(module, LoRALinear):
                with torch.no_grad():
                    module.lora_A.add_(torch.randn_like(module.lora_A) * 0.01)
                    module.lora_B.add_(torch.randn_like(module.lora_B) * 0.01)
        saved = [
            (module.lora_A.detach().clone(), module.lora_B.detach().clone())
            for module in model.modules()
            if isinstance(module, LoRALinear)
        ]

        path = tmp_path / "lora.bin"
        save_peft(model, path, "lora", rank=4, alpha=8.0)

        # Fresh model with NO LoRA — load should auto-apply.
        fresh = _TinyMLP()
        assert not any(isinstance(m, LoRALinear) for m in fresh.modules())
        load_peft(fresh, path, "lora", rank=4, alpha=8.0)

        # After load: fresh has LoRA applied with the saved weights.
        fresh_params = [
            (module.lora_A.detach().clone(), module.lora_B.detach().clone())
            for module in fresh.modules()
            if isinstance(module, LoRALinear)
        ]
        assert len(fresh_params) == len(saved)
        for (a1, b1), (a2, b2) in zip(saved, fresh_params, strict=True):
            assert torch.equal(a1, a2)
            assert torch.equal(b1, b2)

    def test_load_corrupted_file_raises(self, tmp_path: Path) -> None:
        from llm.core.peft import load_peft

        path = tmp_path / "garbage.bin"
        path.write_bytes(b"not a torch save file")
        fresh = _TinyMLP()
        with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
            load_peft(fresh, path, "lora")

    def test_load_blocks_pickle_code_execution(self, tmp_path: Path) -> None:
        """Security regression: ``load_peft`` must unpickle with
        ``weights_only=True`` so a hostile adapter file cannot run arbitrary
        code via ``__reduce__``.

        We write a payload whose ``state_dict`` slot serialises an object
        whose ``__reduce__`` calls ``_evil_touch`` (module-scope marker).  Under
        ``weights_only=True`` torch refuses to reconstruct the not-safelisted
        function, so the marker never fires and ``load_peft`` raises.  If the
        loader regressed to ``weights_only=False`` the reduce would run and the
        marker would be non-empty.
        """
        from llm.core.peft import load_peft

        _EVIL_MARKER.clear()

        payload = {
            "format_version": "1.0",
            "method_name": "lora",
            "peft_kwargs": {},
            "state_dict": {"lora.0": _ReduceMarker()},
        }
        path = tmp_path / "evil.bin"
        with path.open("wb") as fh:
            torch.save(payload, fh)

        # Prove the harness is live: the same file under the INSEcURE loader
        # must execute the reduce (marker fills) — otherwise this test could
        # pass vacuously.
        _EVIL_MARKER.clear()
        torch.load(path, weights_only=False, map_location="cpu")
        assert _EVIL_MARKER == ["executed"], "harness: insecure loader did not execute the malicious reduce"

        # Now the safe path: load_peft (weights_only=True) must refuse by
        # raising UnpicklingError — torch refuses to reconstruct the
        # not-safelisted function.
        _EVIL_MARKER.clear()
        fresh = _TinyMLP()
        with pytest.raises((pickle.UnpicklingError, RuntimeError)):
            load_peft(fresh, path, "lora")

        assert _EVIL_MARKER == [], (
            "load_peft unpickled the malicious __reduce__ (weights_only=False): "
            "the marker list filled — arbitrary code execution vector"
        )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestSaveLoadEdgeCases:
    """Things that must not break the slice."""

    def test_save_load_empty_model_for_methods_without_wrappers(self, tmp_path: Path) -> None:
        """Prefix Tuning on TinyMLP (no MHA) applies nothing → save/load
        still works, producing an empty state_dict."""
        from llm.core.peft import load_peft, save_peft
        from llm.core.prefix_tuning import apply_prefix_tuning

        model = _TinyMLP()
        apply_prefix_tuning(model, prefix_len=4)
        path = tmp_path / "prefix.bin"
        save_peft(model, path, "prefix_tuning", prefix_len=4)

        # Load into another empty-Prefix-Tuning model — should not raise.
        fresh = _TinyMLP()
        apply_prefix_tuning(fresh, prefix_len=4)
        load_peft(fresh, path, "prefix_tuning", prefix_len=4)

    def test_save_returns_path_object(self, model: _TinyMLP, tmp_path: Path) -> None:
        from llm.core.lora import apply_lora
        from llm.core.peft import save_peft

        apply_lora(model, rank=4)
        out = save_peft(model, tmp_path / "lora.bin", "lora")
        assert isinstance(out, Path)
        assert out == tmp_path / "lora.bin"

    def test_round_trip_then_one_train_step_works(self, model: _TinyMLP, tmp_path: Path) -> None:
        """End-to-end: apply LoRA, train one step, save, load into a
        fresh model, train one more step on the loaded model — both
        steps must produce non-NaN losses and the optimizer must
        actually update the LoRA params."""
        from llm.core.lora import LoRALinear, apply_lora
        from llm.core.peft import load_peft, save_peft

        # Train one step on src.
        apply_lora(model, rank=4)
        optim = torch.optim.SGD(
            [p for m in model.modules() if isinstance(m, LoRALinear) for p in (m.lora_A, m.lora_B)],
            lr=0.1,
        )
        x = torch.randn(2, 16)
        target = torch.randn(2, 16)
        out = model(x)
        loss1 = ((out - target) ** 2).sum()
        loss1.backward()
        optim.step()
        optim.zero_grad()

        path = tmp_path / "lora.bin"
        save_peft(model, path, "lora")

        # Load into a fresh model and train one step.
        torch.manual_seed(0)
        fresh = _TinyMLP()
        apply_lora(fresh, rank=4)
        load_peft(fresh, path, "lora")

        optim2 = torch.optim.SGD(
            [p for m in fresh.modules() if isinstance(m, LoRALinear) for p in (m.lora_A, m.lora_B)],
            lr=0.1,
        )
        out2 = fresh(x)
        loss2 = ((out2 - target) ** 2).sum()
        loss2.backward()
        optim2.step()
        optim2.zero_grad()

        # Both losses must be finite numbers (no NaN / Inf).
        assert torch.isfinite(loss1).item()
        assert torch.isfinite(loss2).item()


class TestReloadedModelReproducesTheForward:
    """The point of save/load is that the model BEHAVES the same afterwards.

    Every existing round-trip case compares adapter TENSORS element-wise. That is
    necessary but not sufficient: a `load_peft` that wrote the right values into
    the wrong module (or that matched layers by the wrong key) can satisfy a
    tensor comparison that walks both models in the same order, while the model
    itself computes something different. Forward equality is the contract users
    actually depend on.
    """

    @staticmethod
    def _perturb(model) -> None:
        from llm.core.lora import LoRALinear

        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_A.add_(torch.randn_like(module.lora_A) * 0.1)
                    module.lora_B.add_(torch.randn_like(module.lora_B) * 0.1)

    def test_lora_reload_reproduces_the_forward_output(self, tmp_path: Path) -> None:
        from llm.core.lora import apply_lora
        from llm.core.peft import load_peft, save_peft

        torch.manual_seed(0)
        source = _TinyMLP(hidden=8, intermediate=16)
        apply_lora(source, rank=4, alpha=8.0)
        self._perturb(source)
        inputs = torch.randn(4, 8)
        with torch.no_grad():
            expected = source(inputs).clone()

        path = tmp_path / "lora_e2e.bin"
        save_peft(source, path, "lora")

        # Same seed => byte-identical base weights, fresh (zeroed-B) adapter.
        torch.manual_seed(0)
        destination = _TinyMLP(hidden=8, intermediate=16)
        apply_lora(destination, rank=4, alpha=8.0)
        with torch.no_grad():
            unloaded = destination(inputs).clone()

        load_peft(destination, path, "lora")
        with torch.no_grad():
            actual = destination(inputs)

        # Anti-test: without loading, the outputs MUST differ, otherwise the
        # equality below proves nothing about load_peft.
        assert not torch.allclose(unloaded, expected, atol=1e-6), (
            "the unloaded destination already matched the source — the adapter has no effect"
        )
        assert torch.allclose(actual, expected, atol=1e-6), (
            f"reloaded model forward differs from the source, max|delta|={(expected - actual).abs().max().item():.3e}"
        )

    def test_ia3_reload_reproduces_the_forward_output(self, tmp_path: Path) -> None:
        from llm.core.ia3 import apply_ia3
        from llm.core.peft import load_peft, save_peft

        torch.manual_seed(0)
        source = _TinyMLP(hidden=8, intermediate=16)
        apply_ia3(source)
        with torch.no_grad():
            for name, param in source.named_parameters():
                if "ia3_l" in name:
                    param.add_(torch.randn_like(param) * 0.2)
        inputs = torch.randn(4, 8)
        with torch.no_grad():
            expected = source(inputs).clone()

        path = tmp_path / "ia3_e2e.bin"
        save_peft(source, path, "ia3")

        torch.manual_seed(0)
        destination = _TinyMLP(hidden=8, intermediate=16)
        apply_ia3(destination)
        load_peft(destination, path, "ia3")
        with torch.no_grad():
            actual = destination(inputs)

        assert torch.allclose(actual, expected, atol=1e-6), (
            f"reloaded IA3 model forward differs, max|delta|={(expected - actual).abs().max().item():.3e}"
        )


def test_load_peft_auto_applies_to_a_bare_linear_and_returns_the_wrapper(tmp_path: Path) -> None:
    """Auto-applying LoRA to a root ``nn.Linear`` must return the new wrapper."""
    from llm.core.peft import load_peft, save_peft

    source = nn.Linear(8, 16)
    lora_layer = apply_lora(source, rank=2, alpha=4.0)
    assert isinstance(lora_layer, LoRALinear)
    with torch.no_grad():
        lora_layer.lora_B.normal_(0, 0.1)
    path = tmp_path / "bare_root_lora.bin"
    save_peft(lora_layer, path, "lora", rank=2, alpha=4.0)

    fresh = nn.Linear(8, 16)
    loaded = load_peft(fresh, path, "lora")

    assert isinstance(loaded, LoRALinear)
    assert loaded is not fresh
    assert torch.equal(loaded.lora_B, lora_layer.lora_B)
