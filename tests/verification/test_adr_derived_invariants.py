"""Invariants derived from ADR contracts (Round 6, task-14).

Evidence for PAGED-1 (ADR-004), IDS-1 (serving ID surface), EXPORT-REG-1
(ADR-005) and JSON-1 (ADR-017).

Run with::

    uv run --frozen pytest tests/verification/test_adr_derived_invariants.py -q
"""

from __future__ import annotations

import re

import pytest
import torch

from llm.export.registry import EXPORT_REGISTRY, ensure_exporters_registered, export_model
from llm.serving.ids import new_prefixed_id, new_request_id, new_response_id
from llm.serving.json_grammar import validate_against_schema

pytestmark = pytest.mark.quick


def _dense_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
) -> torch.Tensor:
    """Plain scaled dot-product attention over [H, S, D] tensors."""
    scores = torch.matmul(q, k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    if causal:
        seq_len = q.shape[1]
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def test_paged_1_paged_attention_matches_dense_reference_on_scrambled_blocks():
    """PAGED-1 (ADR-004): physical block order does not change attention.

    The kernel gathers logical positions through ``block_tables``; the output
    must equal dense attention over the same tokens for both a causal prefill
    (5 query rows) and a decode row (full cached context). This is the ADR's
    "block table maps logical to physical" contract checked numerically.
    """
    from llm.core.paged_attention.attention import paged_attention_forward

    torch.manual_seed(0)
    block_size, seq_len, num_blocks = 2, 5, 6
    k_cache = torch.randn(num_blocks, 1, block_size, 3)
    v_cache = torch.randn(num_blocks, 1, block_size, 3)
    table = torch.tensor([[3, 0, 5]])  # scrambled logical block order
    logical_k = torch.cat([k_cache[block] for block in table[0].tolist()], dim=1)[:, :seq_len]
    logical_v = torch.cat([v_cache[block] for block in table[0].tolist()], dim=1)[:, :seq_len]

    q_prefill = torch.randn(1, 1, seq_len, 3)
    out = paged_attention_forward(
        q=q_prefill,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=table,
        seq_lens=torch.tensor([seq_len]),
        num_kv_heads=1,
        block_size=block_size,
        query_lens=torch.tensor([seq_len]),
    )
    expected = _dense_attention_reference(q_prefill[0], logical_k, logical_v, causal=True).unsqueeze(0)
    assert torch.allclose(out, expected, atol=1e-5), "paged prefill diverged from dense causal attention"

    q_decode = torch.randn(1, 1, 1, 3)
    out_decode = paged_attention_forward(
        q=q_decode,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=table,
        seq_lens=torch.tensor([seq_len]),
        num_kv_heads=1,
        block_size=block_size,
        query_lens=torch.tensor([1]),
    )
    expected_decode = _dense_attention_reference(q_decode[0], logical_k, logical_v, causal=False).unsqueeze(0)
    assert torch.allclose(out_decode, expected_decode, atol=1e-5), "paged decode did not attend the full context"


def test_ids_1_minted_ids_are_well_formed_and_unique_on_a_finite_sample():
    """IDS-1: identifiers are well-formed hex with unique random tails.

    ``new_request_id`` is a 32-char lowercase hex UUID7 hex; prefixed ids are
    ``prefix + 12/16 random hex tail``. Uniqueness is a probabilistic property
    (uuid7 random bits), so this is tested, not proved.
    """
    request_ids = [new_request_id() for _ in range(300)]
    assert all(re.fullmatch(r"[0-9a-f]{32}", value) for value in request_ids)
    assert len(set(request_ids)) == len(request_ids)

    prefixed = [new_prefixed_id("cmpl-") for _ in range(300)]
    assert all(re.fullmatch(r"cmpl-[0-9a-f]{12}", value) for value in prefixed)
    assert len(set(prefixed)) == len(prefixed)

    responses = [new_response_id() for _ in range(300)]
    assert all(re.fullmatch(r"resp_[0-9a-f]{16}", value) for value in responses)
    assert len(set(responses)) == len(responses)


def test_export_reg_1_export_registry_is_idempotent_total_and_dispatchable():
    """EXPORT-REG-1 (ADR-005): built-ins exist, bootstrap is idempotent, unknown names fail.

    After ``ensure_exporters_registered`` the registry contains the reference
    ``onnx`` and cache-aware ``onnx-generation`` factories (plus entry-point
    targets); a second bootstrap changes neither the names nor the factory
    identities. ``export_model`` is a single dispatch path: an unknown target
    raises ``ValueError`` listing the sorted available names before touching the
    model. The registry itself already has the REG-1..3 duplicate/identity
    contracts.
    """
    ensure_exporters_registered()
    names = EXPORT_REGISTRY.names()
    assert {"onnx", "onnx-generation"} <= set(names)
    identities = {name: EXPORT_REGISTRY.get(name) for name in names}
    assert all(callable(factory) for factory in identities.values())

    ensure_exporters_registered()
    assert EXPORT_REGISTRY.names() == names
    assert {name: EXPORT_REGISTRY.get(name) for name in names} == identities

    with pytest.raises(ValueError, match="not found in ExportBackend registry"):
        export_model("no-such-target", None, "out.bin")
    message = None
    try:
        export_model("no-such-target", None, "out.bin")
    except ValueError as exc:
        message = str(exc)
    assert message is not None
    assert ", ".join(names) in message


def test_json_1_schema_validation_contract_matches_adr_017():
    """JSON-1 (ADR-017, tested): the post-generation schema checker reports paths.

    ``validate_against_schema`` accepts a document satisfying the supported
    keywords and reports a JSON path for each violation class the ADR names:
    ``type``, ``required``, ``enum``, ``additionalProperties: false``. It is a
    hand-written finite checker (the ADR deliberately avoids ``jsonschema``), so
    the behaviour is sampled over one schema and its violation classes.
    """
    schema = {
        "type": "object",
        "required": ["a"],
        "properties": {
            "a": {"type": "integer", "enum": [1, 2]},
            "b": {"type": "string"},
            "items": {"type": "array", "items": {"type": "integer"}},
        },
        "additionalProperties": False,
    }
    assert validate_against_schema({"a": 1, "b": "x", "items": [1, 2]}, schema) == []
    cases = {
        "enum": ({"a": 3}, r"\$\.a.*not one of"),
        "required": ({"b": "x"}, r"\$.*missing required property 'a'"),
        "type": ({"a": "x"}, r"\$\.a.*expected integer"),
        "additional": ({"a": 1, "c": 2}, r"\$.*unexpected property 'c'"),
    }
    for name, (value, pattern) in cases.items():
        problems = validate_against_schema(value, schema)
        assert problems, f"{name}: invalid document accepted"
        assert any(re.search(pattern, problem) for problem in problems), f"{name}: missing path in {problems}"

    # Unknown keywords are ignored rather than guessed at (ADR-017).
    assert validate_against_schema({"a": 1}, {"type": "object", "unknownKeyword": True}) == []
