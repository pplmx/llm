"""Invariants for serving auth, bind-safety and error-code mapping.

Evidence for AUTH-1 and ERR-1 in ``docs/verification/invariants.md``.

Both surfaces are finite decision tables (host classes x key classes, and
enum-code → HTTP status), so the tests enumerate them completely; neither needs
a running server or a network.

Run with::

    uv run --frozen pytest tests/verification/test_serving_invariants.py -q
"""

from __future__ import annotations

import pytest

from llm.serving.auth import assert_safe_bind, is_loopback, is_placeholder_secret
from llm.serving.errors import APIError, ErrorCode, default_status_for

pytestmark = pytest.mark.quick


def test_auth_fail_closed_bind_guard_is_total_over_its_input_classes():
    """AUTH-1: the bind guard refuses anonymous non-loopback binds and placeholders.

    Enumerated over the declared host classes (loopback / public) and key classes
    (None, empty, placeholder, real secret):
    loopback + no key is allowed; non-loopback + no key raises; a placeholder
    raises on EVERY bind (it is published in the repo, so "auth on" is false);
    a real key always allows the bind. This is the security invariant that keeps
    ``uvicorn llm.serving.api:app`` from serving anonymously.
    """
    loopback_hosts = ("127.0.0.1", "127.5.6.7", "localhost", "::1", "[::1]", "::ffff:127.0.0.1")
    public_hosts = ("0.0.0.0", "::", "10.0.0.1", "192.168.1.5", "localhost.evil.com")  # noqa: S104 - negative case
    placeholders = ("REPLACE_WITH_RANDOM_32_BYTE_HEX", "changeme", "<your-api-key>", "Placeholder")
    real_key = "9f2a8c6d4e1b3a5c7d9e0f2a4b6c8d1e"

    for host in loopback_hosts:
        assert is_loopback(host)
        assert_safe_bind(host, None)
        assert_safe_bind(host, real_key)
        for placeholder in placeholders:
            with pytest.raises(RuntimeError, match="placeholder"):
                assert_safe_bind(host, placeholder)

    for host in public_hosts:
        assert not is_loopback(host)
        with pytest.raises(RuntimeError, match="api_key is not set"):
            assert_safe_bind(host, None)
        with pytest.raises(RuntimeError, match="api_key is not set"):
            assert_safe_bind(host, "")
        assert_safe_bind(host, real_key)
        for placeholder in placeholders:
            with pytest.raises(RuntimeError, match="placeholder"):
                assert_safe_bind(host, placeholder)

    assert is_placeholder_secret(None) is False
    assert is_placeholder_secret("") is False
    assert is_placeholder_secret(real_key) is False
    for placeholder in placeholders:
        assert is_placeholder_secret(placeholder)


def test_auth_2_loopback_classification_parses_ip_literals_only():
    """AUTH-2 (fixed): only real loopback IP literals are trusted as loopback.

    ``is_loopback`` now parses the value with ``ipaddress.ip_address`` (plus the
    exact ``localhost`` name, bracketed IPv6 and IPv4-mapped IPv6). A DNS name
    beginning with ``127.`` is no longer loopback, so it cannot pass the
    anonymous-bind guard. Regression counterexamples:
    ``is_loopback("127.attacker.example")`` / ``"127.0.0.1.example.com"`` are
    False and ``assert_safe_bind("127.attacker.example", None)`` raises.
    Lead's counterpart:
    ``tests/serving/test_api_key.py::TestIsLoopback::test_127_prefixed_hostnames_are_not_loopback``
    and ``::test_safe_bind_rejects_a_127_prefixed_hostname_without_key``.
    """
    for host in ("127.attacker.example", "127.0.0.1.example.com", "127."):
        assert not is_loopback(host), f"{host!r} was classified as loopback"
    with pytest.raises(RuntimeError, match="api_key is not set"):
        assert_safe_bind("127.0.0.1.example.com", None)

    # The IP-literal/mapped forms that ARE loopback remain accepted.
    for host in ("127.0.0.1", "127.5.6.7", "::1", "[::1]", "::ffff:127.0.0.1", "localhost"):
        assert is_loopback(host), f"{host!r} should be loopback"
    for host in ("::ffff:10.0.0.1", "0.0.0.0", "10.0.0.1", "localhost.evil.com"):  # noqa: S104 - negative case
        assert not is_loopback(host), f"{host!r} should not be loopback"


def test_error_codes_map_to_stable_http_statuses_and_api_errors_use_them():
    """ERR-1: the code→status table is total over ``ErrorCode`` and is the default.

    Enumerated over the whole enum: every code has a 4xx/5xx default, ``APIError``
    adopts it, an explicit override wins, and the documented retryable/terminal
    classes keep their statuses (503 for queue-full/model-unavailable, 429 rate
    limit, 504 timeout). The strings are public API, so this table is the
    contract clients branch on.
    """
    codes = list(ErrorCode)
    assert set(codes) == {
        ErrorCode.INVALID_REQUEST,
        ErrorCode.UNAUTHORIZED,
        ErrorCode.NOT_FOUND,
        ErrorCode.METHOD_NOT_ALLOWED,
        ErrorCode.RATE_LIMITED,
        ErrorCode.TIMEOUT,
        ErrorCode.QUEUE_FULL,
        ErrorCode.MODEL_UNAVAILABLE,
        ErrorCode.PAYLOAD_TOO_LARGE,
        ErrorCode.INTERNAL,
    }
    seen_statuses = {}
    for code in codes:
        status = default_status_for(code)
        assert isinstance(status, int)
        assert 400 <= status <= 599
        error = APIError(code, "message")
        assert error.status_code == status
        assert error.code == code
        overridden = APIError(code, "message", status_code=418)
        assert overridden.status_code == 418
        seen_statuses[code] = status

    assert seen_statuses[ErrorCode.QUEUE_FULL] == 503
    assert seen_statuses[ErrorCode.MODEL_UNAVAILABLE] == 503
    assert seen_statuses[ErrorCode.RATE_LIMITED] == 429
    assert seen_statuses[ErrorCode.TIMEOUT] == 504
    assert seen_statuses[ErrorCode.INVALID_REQUEST] == 400
    assert seen_statuses[ErrorCode.UNAUTHORIZED] == 403
