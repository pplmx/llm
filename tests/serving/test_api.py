import pytest
from fastapi.testclient import TestClient

from llm.serving.api import app
from tests.support.tokenizers import StubTokenizer


@pytest.fixture
def oov_client(monkeypatch, device):
    """TestClient backed by a real tiny model + SimpleCharacterTokenizer.

    The char tokenizer raises ``KeyError`` for characters outside its corpus,
    exercising the router's error mapping for out-of-vocabulary prompts — the default ``StubTokenizer`` never raises.
    """
    from unittest.mock import MagicMock

    import torch

    from llm.generation.backends import EagerGenerationBackend
    from llm.models.decoder import DecoderModel
    from llm.serving.auth import api_key_header
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.config import ServingConfig
    from llm.serving.generation_service import ServingGenerationService
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    torch.manual_seed(0)
    tiny_model = DecoderModel(
        vocab_size=100,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=16,
        device=device,
    )
    tokenizer = SimpleCharacterTokenizer(["abc"])  # only a/b/c (+PAD)

    real_service = ServingGenerationService(
        model=tiny_model,
        tokenizer=tokenizer,
        backend=EagerGenerationBackend(),
        device=device,
    )
    monkeypatch.setattr(
        ServingGenerationService,
        "from_config",
        classmethod(lambda cls, config, **kw: real_service),
    )
    monkeypatch.setattr(
        ContinuousBatchingEngine,
        "from_serving_config",
        classmethod(lambda cls, config, **kw: MagicMock()),
    )
    monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

    cfg = ServingConfig(
        api_key="test-key",
        request_timeout=30.0,
        device=str(device),
        generation_backend="eager",
    )
    with TestClient(app) as c:
        monkeypatch.setattr("llm.serving.routers.generate.generation_service", real_service)
        monkeypatch.setattr("llm.serving.routers.generate.config", cfg)
        monkeypatch.setattr("llm.serving.routers.chat.config", cfg)
        c.headers[api_key_header.model.name] = "test-key"
        yield c


@pytest.mark.slow
def test_generate_oov_prompt_returns_400_not_500(oov_client):
    """Regression: an out-of-vocabulary character in the prompt
    raises ``KeyError`` from the char tokenizer; the router must surface it as
    a 4xx (client-caused), not a 500 'Internal server error'."""
    payload = {"prompt": "héllo", "max_new_tokens": 2, "temperature": 0.0}
    response = oov_client.post("/generate", json=payload)
    assert response.status_code == 400, response.text
    assert "not found in tokenizer" in response.text


@pytest.mark.slow
def test_batch_generate_oov_prompt_returns_400(oov_client):
    """Same OOV→400 mapping on the batch endpoint."""
    payload = {"prompts": ["hello", "wörld"], "max_new_tokens": 2, "temperature": 0.0}
    response = oov_client.post("/batch_generate", json=payload)
    assert response.status_code == 400, response.text
    assert "not found in tokenizer" in response.text


@pytest.mark.slow
def test_generate_stream_oov_prompt_returns_400(oov_client):
    """A streaming OOV prompt must also fail as a client 400 (validated before
    the SSE starts), not leak 'Error: KeyError' inside a 200 stream."""
    payload = {"prompt": "héllo", "max_new_tokens": 2, "temperature": 0.0, "stream": True}
    response = oov_client.post("/generate", json=payload)
    assert response.status_code == 400, response.text
    assert "not found in tokenizer" in response.text


@pytest.mark.slow
def test_chat_completions_oov_prompt_returns_400_not_500(oov_client):
    """Regression: an out-of-vocabulary character in the chat
    message content raises ``KeyError`` from the char tokenizer; the chat
    router must map it to a client 400 (like the ``/generate`` sibling), not
    fall through to the generic handler and surface a 500 'Internal server
    error'."""
    payload = {
        "model": "tiny",
        "messages": [{"role": "user", "content": "héllo"}],
        "max_tokens": 2,
        "temperature": 0.0,
    }
    response = oov_client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 400, response.text
    assert "not found in tokenizer" in response.text


@pytest.mark.slow
def test_generate_stream_oversized_max_new_tokens_returns_400(oov_client):
    """Regression: streaming /generate with
    ``max_new_tokens >= model.max_seq_len`` must be a client 400 before the
    SSE starts — not a 200 stream containing an in-band 'Error: ValueError'
    (the eager service rejects it, but only once the generator runs)."""
    payload = {"prompt": "abc", "max_new_tokens": 16, "stream": True}  # model max_seq_len=16
    response = oov_client.post("/generate", json=payload)
    assert response.status_code == 400, response.text
    assert "max_new_tokens" in response.text


@pytest.mark.slow
def test_chat_stream_oov_prompt_returns_400(oov_client):
    """Regression: a streaming chat with un-encodable content
    must be a client 400 before the SSE starts, not a 200 stream containing
    'Error: KeyError'."""
    payload = {
        "model": "tiny",
        "messages": [{"role": "user", "content": "héllo"}],
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": True,
    }
    response = oov_client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 400, response.text
    assert "not found in tokenizer" in response.text


@pytest.mark.slow
def test_chat_stream_oversized_max_tokens_returns_400(oov_client):
    """Regression: a streaming chat with
    ``max_tokens >= model.max_seq_len`` must be a client 400 pre-SSE (here
    the encodability check on the rendered prompt may legitimately fire
    first for the tiny abc-corpus tokenizer — the contract is the 400 status
    before any SSE bytes, not a 200 stream with an in-band error)."""
    payload = {
        "model": "tiny",
        "messages": [{"role": "user", "content": "abc"}],
        "max_tokens": 16,  # model max_seq_len=16
        "temperature": 0.0,
        "stream": True,
    }
    response = oov_client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 400, response.text


@pytest.mark.slow
def test_health_check(client):
    """测试健康检查端点."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.slow
def test_generate_text(client):
    """测试普通文本生成 (非流式)."""
    payload = {"prompt": "hello", "max_new_tokens": 10, "temperature": 0.5, "top_k": 5}

    response = client.post("/generate", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "generated_text" in data
    assert "token_count" in data
    # Regression: the eager backend returns prompt+completion;
    # the route must strip the prompt so generated_text is the completion only
    # and token_count counts generated tokens, not prompt chars. Since
    # the count comes from re-encoding the completion with the serving
    # tokenizer (``StubTokenizer.encode`` here returns a fixed [1,2,3]), so it
    # is the tokenizer's token count, not a character count.
    assert not data["generated_text"].startswith(payload["prompt"])
    assert data["token_count"] == len(StubTokenizer().encode(data["generated_text"]))


@pytest.mark.slow
def test_generate_advanced_params(client):
    """测试高级采样参数 (top_p, repetition_penalty)."""
    payload = {"prompt": "hello", "max_new_tokens": 10, "temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.2}

    response = client.post("/generate", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "generated_text" in data
    # Non-streaming /generate must not echo the prompt.
    assert not data["generated_text"].startswith(payload["prompt"])
    # Token-count is the serving tokenizer's count of the completion,
    # not a character count.
    assert data["token_count"] == len(StubTokenizer().encode(data["generated_text"]))


def test_token_count_uses_tokenizer_not_char_length(monkeypatch):
    """: non-streaming token counts re-encode with the serving tokenizer,
    so a multi-char-token tokenizer (HF/BPE) reports the true token count
    instead of the character count the routes used before."""
    from types import SimpleNamespace

    import llm.serving.routers.generate as gen

    class _BpeishToks:
        """Tokenizer whose tokens span multiple chars (like a BPE merge)."""

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3] if len(text) > 2 else [1]

    monkeypatch.setattr(gen, "generation_service", SimpleNamespace(tokenizer=_BpeishToks()))
    assert gen._token_count("abcdef") == 3, "multi-char tokens: 3 tokens, not 6 chars"
    assert gen._token_count("ab") == 1

    # No tokenizer configured -> char-count fallback (char-level tokenizers).
    monkeypatch.setattr(gen, "generation_service", SimpleNamespace(tokenizer=None))
    assert gen._token_count("abcdef") == 6


@pytest.mark.slow
def test_generate_stream(client):
    """测试流式文本生成."""
    payload = {"prompt": "hello", "max_new_tokens": 10, "stream": True}

    with client.stream("POST", "/generate", json=payload) as response:
        assert response.status_code == 200
        # 检查是否为流式响应
        assert "text/event-stream" in response.headers["content-type"]

        chunks = [line for line in response.iter_lines() if line]

        # 验证确实收到了数据 chunk
        assert len(chunks) > 0
        # 拼接后的文本应该包含 prompt (SimpleTokenizer 特性)
        full_text = "".join(chunks)
        assert len(full_text) >= len(payload["prompt"])


@pytest.mark.slow
def test_generate_invalid_params(client):
    """测试无效参数."""
    payload = {
        "prompt": "hello",
        "max_new_tokens": 0,  # 无效: < 1
    }
    response = client.post("/generate", json=payload)
    assert response.status_code == 422


@pytest.mark.slow
def test_metrics_endpoint(client):
    """测试 Prometheus 指标端点."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text


@pytest.mark.slow
def test_metrics_endpoint_requires_api_key_when_configured(monkeypatch):
    """Regression: with ``api_key`` set, the Prometheus
    /metrics endpoint must be guarded like the inference routes — 403 without
    the key, 200 with it. Previously ``Instrumentator.expose`` registered a
    plain, unauthenticated GET /metrics."""
    from unittest.mock import MagicMock

    import llm.serving.api as api_module
    from llm.serving.api import app, config
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.generation_service import ServingGenerationService

    # Keep the lifespan memory-free (guard-only test).
    monkeypatch.setattr(
        ServingGenerationService,
        "from_config",
        classmethod(lambda cls, config, **kw: MagicMock()),
    )
    monkeypatch.setattr(
        ContinuousBatchingEngine,
        "from_serving_config",
        classmethod(lambda cls, config, **kw: MagicMock()),
    )
    monkeypatch.setattr(api_module, "_log_server_config", lambda *a, **kw: None)

    original_key = config.api_key
    config.api_key = "test-key"
    try:
        with TestClient(app) as c:
            # Without a key: 403.
            resp = c.get("/metrics")
            assert resp.status_code == 403, resp.text
            # With the correct key: 200 + metrics payload.
            c.headers["X-API-Key"] = "test-key"
            resp = c.get("/metrics")
            assert resp.status_code == 200, resp.text
            assert "http_requests_total" in resp.text
    finally:
        config.api_key = original_key


@pytest.mark.slow
def test_batch_generate_basic(client):
    """测试批处理生成 - 多个 prompt."""
    payload = {
        "prompts": ["hello", "world", "test"],
        "max_new_tokens": 5,
        "temperature": 0.5,
    }
    response = client.post("/batch_generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert len(data["results"]) == 3
    for result in data["results"]:
        assert "generated_text" in result
        assert "token_count" in result


@pytest.mark.slow
def test_batch_generate_single(client):
    """测试批处理生成 - 单个 prompt (退化情况)."""
    payload = {"prompts": ["hello"], "max_new_tokens": 5}
    response = client.post("/batch_generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 1


@pytest.mark.slow
def test_batch_generate_empty(client):
    """测试批处理生成 - 空列表边界."""
    payload = {"prompts": [], "max_new_tokens": 5}
    response = client.post("/batch_generate", json=payload)
    # Pydantic 验证应拒绝空列表
    assert response.status_code == 422


@pytest.mark.slow
def test_generate_stream_error_yields_error_chunk(monkeypatch):
    """Streaming /generate: if generation raises, the stream yields an error
    chunk rather than crashing the response."""
    from unittest.mock import MagicMock

    import llm.serving.routers.generate as generate_module
    from llm.serving.api import app, config
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.generation_service import ServingGenerationService

    original_key = config.api_key
    config.api_key = "test-key"

    try:
        mock = MagicMock()
        mock.stream.side_effect = RuntimeError("stream exploded")
        mock.generate.return_value = "ok"
        monkeypatch.setattr(ServingGenerationService, "from_config", classmethod(lambda cls, config, **kw: MagicMock()))
        monkeypatch.setattr(
            ContinuousBatchingEngine,
            "from_serving_config",
            classmethod(lambda cls, config, **kw: MagicMock()),
        )
        monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

        with TestClient(app) as c:
            c.headers["X-API-Key"] = "test-key"
            monkeypatch.setattr(generate_module, "generation_service", mock)
            payload = {"prompt": "hello", "max_new_tokens": 5, "stream": True}
            with c.stream("POST", "/generate", json=payload) as response:
                assert response.status_code == 200
                chunks = [line for line in response.iter_lines() if line]
                assert any("Error:" in chunk for chunk in chunks)
    finally:
        config.api_key = original_key


@pytest.mark.slow
def test_generate_stream_acquires_inference_semaphore(monkeypatch):
    """Regression: ``/generate?stream=true`` must acquire the
    inference semaphore for the *lifetime of the stream*, exactly like the
    chat streaming route. The original concurrency-control fix scoped the
    semaphore to the non-streaming handlers and chat streaming but missed
    this route, leaving /generate streaming unbounded past
    ``max_concurrent_requests``.
    """
    import asyncio
    from unittest.mock import MagicMock

    import llm.serving.routers.generate as generate_module
    from llm.serving.api import app, config
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.generation_service import ServingGenerationService

    class _RecordingSemaphore:
        """Wraps a real ``asyncio.Semaphore(1)`` and counts enter/exit."""

        def __init__(self):
            self.sem = asyncio.Semaphore(1)
            self.entered = 0
            self.exited = 0

        async def __aenter__(self):
            await self.sem.acquire()
            self.entered += 1

        async def __aexit__(self, *exc):
            self.sem.release()
            self.exited += 1

    original_key = config.api_key
    config.api_key = "test-key"

    try:
        mock = MagicMock()
        mock.stream.return_value = iter(["tok1", "tok2"])
        monkeypatch.setattr(ServingGenerationService, "from_config", classmethod(lambda cls, config, **kw: MagicMock()))
        monkeypatch.setattr(
            ContinuousBatchingEngine,
            "from_serving_config",
            classmethod(lambda cls, config, **kw: MagicMock()),
        )
        monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

        with TestClient(app) as c:
            c.headers["X-API-Key"] = "test-key"
            monkeypatch.setattr(generate_module, "generation_service", mock)
            recording = _RecordingSemaphore()
            monkeypatch.setattr(generate_module, "inference_semaphore", recording)
            payload = {"prompt": "hello", "max_new_tokens": 5, "stream": True}
            with c.stream("POST", "/generate", json=payload) as response:
                assert response.status_code == 200
                chunks = [line for line in response.iter_lines() if line]
                # No stop/newlines in the stream, so the two mock tokens
                # arrive concatenated as one SSE payload; the route frames
                # each payload as a ``data:`` line and terminates the stream
                # with the ``[DONE]`` sentinel.
                payloads = [c.removeprefix("data: ") for c in chunks if c.startswith("data: ")]
                assert payloads[-1] == "[DONE]", chunks
                assert "".join(payloads[:-1]) == "tok1tok2"

        # The semaphore was acquired exactly once and released when the
        # stream ended.
        assert recording.entered == 1, f"stream should acquire the semaphore once, got {recording.entered}"
        assert recording.exited == 1, f"stream should release the semaphore, got {recording.exited}"
    finally:
        config.api_key = original_key


@pytest.mark.slow
def test_generate_timeout_error_returns_504(monkeypatch):
    """Non-streaming /generate: TimeoutError maps to HTTP 504."""
    from unittest.mock import MagicMock

    import llm.serving.routers.generate as generate_module
    from llm.serving.api import app, config
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.generation_service import ServingGenerationService

    original_key = config.api_key
    config.api_key = "test-key"

    try:
        mock = MagicMock()
        mock.generate.side_effect = TimeoutError("request took too long")
        monkeypatch.setattr(ServingGenerationService, "from_config", classmethod(lambda cls, config, **kw: MagicMock()))
        monkeypatch.setattr(
            ContinuousBatchingEngine,
            "from_serving_config",
            classmethod(lambda cls, config, **kw: MagicMock()),
        )
        monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

        with TestClient(app) as c:
            c.headers["X-API-Key"] = "test-key"
            monkeypatch.setattr(generate_module, "generation_service", mock)
            payload = {"prompt": "hello", "max_new_tokens": 5}
            response = c.post("/generate", json=payload)
            assert response.status_code == 504
    finally:
        config.api_key = original_key


@pytest.mark.slow
def test_generate_runtime_error_returns_503(monkeypatch):
    """Non-streaming /generate: RuntimeError maps to HTTP 503 (model unavailable)."""
    from unittest.mock import MagicMock

    import llm.serving.routers.generate as generate_module
    from llm.serving.api import app, config
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.generation_service import ServingGenerationService

    original_key = config.api_key
    config.api_key = "test-key"

    try:
        mock = MagicMock()
        mock.generate.side_effect = RuntimeError("model crashed")
        monkeypatch.setattr(ServingGenerationService, "from_config", classmethod(lambda cls, config, **kw: MagicMock()))
        monkeypatch.setattr(
            ContinuousBatchingEngine,
            "from_serving_config",
            classmethod(lambda cls, config, **kw: MagicMock()),
        )
        monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

        with TestClient(app) as c:
            c.headers["X-API-Key"] = "test-key"
            monkeypatch.setattr(generate_module, "generation_service", mock)
            payload = {"prompt": "hello", "max_new_tokens": 5}
            response = c.post("/generate", json=payload)
            assert response.status_code == 503
            # the 503 envelope must NOT echo the backend
            # exception text back to the client.
            assert "model crashed" not in response.text
            assert response.json()["error"]["message"] == "Model unavailable during generation"
    finally:
        config.api_key = original_key


@pytest.mark.slow
def test_generate_value_error_returns_400(monkeypatch):
    """Non-streaming /generate: ValueError maps to HTTP 400 (invalid request)."""
    from unittest.mock import MagicMock

    import llm.serving.routers.generate as generate_module
    from llm.serving.api import app, config
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.generation_service import ServingGenerationService

    original_key = config.api_key
    config.api_key = "test-key"

    try:
        mock = MagicMock()
        mock.generate.side_effect = ValueError("bad input")
        monkeypatch.setattr(ServingGenerationService, "from_config", classmethod(lambda cls, config, **kw: MagicMock()))
        monkeypatch.setattr(
            ContinuousBatchingEngine,
            "from_serving_config",
            classmethod(lambda cls, config, **kw: MagicMock()),
        )
        monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

        with TestClient(app) as c:
            c.headers["X-API-Key"] = "test-key"
            monkeypatch.setattr(generate_module, "generation_service", mock)
            payload = {"prompt": "hello", "max_new_tokens": 5}
            response = c.post("/generate", json=payload)
            assert response.status_code == 400
    finally:
        config.api_key = original_key


@pytest.mark.slow
def test_generate_unexpected_error_returns_500(monkeypatch):
    """Non-streaming /generate: unexpected Exception maps to HTTP 500."""
    from unittest.mock import MagicMock

    import llm.serving.routers.generate as generate_module
    from llm.serving.api import app, config
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.generation_service import ServingGenerationService

    original_key = config.api_key
    config.api_key = "test-key"

    try:
        mock = MagicMock()
        mock.generate.side_effect = Exception("something broke")
        monkeypatch.setattr(ServingGenerationService, "from_config", classmethod(lambda cls, config, **kw: MagicMock()))
        monkeypatch.setattr(
            ContinuousBatchingEngine,
            "from_serving_config",
            classmethod(lambda cls, config, **kw: MagicMock()),
        )
        monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

        with TestClient(app) as c:
            c.headers["X-API-Key"] = "test-key"
            monkeypatch.setattr(generate_module, "generation_service", mock)
            payload = {"prompt": "hello", "max_new_tokens": 5}
            response = c.post("/generate", json=payload)
            assert response.status_code == 500
    finally:
        config.api_key = original_key


@pytest.mark.slow
def test_batch_generate_runtime_error_returns_503(monkeypatch):
    """Non-streaming /batch_generate: RuntimeError maps to HTTP 503."""
    from unittest.mock import MagicMock

    import llm.serving.routers.generate as generate_module
    from llm.serving.api import app, config
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.generation_service import ServingGenerationService

    original_key = config.api_key
    config.api_key = "test-key"

    try:
        mock = MagicMock()
        mock.batch_generate.side_effect = RuntimeError("model crashed")
        monkeypatch.setattr(ServingGenerationService, "from_config", classmethod(lambda cls, config, **kw: MagicMock()))
        monkeypatch.setattr(
            ContinuousBatchingEngine,
            "from_serving_config",
            classmethod(lambda cls, config, **kw: MagicMock()),
        )
        monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

        with TestClient(app) as c:
            c.headers["X-API-Key"] = "test-key"
            monkeypatch.setattr(generate_module, "generation_service", mock)
            payload = {"prompts": ["hello"], "max_new_tokens": 5}
            response = c.post("/batch_generate", json=payload)
            assert response.status_code == 503
    finally:
        config.api_key = original_key


@pytest.mark.slow
def test_auth_enforcement(monkeypatch):
    """测试 API Key 验证."""
    from unittest.mock import MagicMock

    import llm.serving.routers.generate as generate_module
    from llm.serving.api import app, config
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.generation_service import ServingGenerationService

    # 模拟设置 API Key
    original_key = config.api_key
    config.api_key = "secret-key"

    try:
        mock = MagicMock()
        mock.generate.return_value = "ok"
        monkeypatch.setattr(ServingGenerationService, "from_config", classmethod(lambda cls, config, **kw: MagicMock()))
        monkeypatch.setattr(
            ContinuousBatchingEngine, "from_serving_config", classmethod(lambda cls, config, **kw: MagicMock())
        )
        monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

        with TestClient(app) as c:
            monkeypatch.setattr(generate_module, "generation_service", mock)
            # 1. 无 Key 请求 -> 403
            response = c.post("/generate", json={"prompt": "hi"})
            assert response.status_code == 403

            # 2. 错误 Key -> 403
            response = c.post("/generate", json={"prompt": "hi"}, headers={"X-API-Key": "wrong-key"})
            assert response.status_code == 403

            # 3. 正确 Key -> 200
            response = c.post("/generate", json={"prompt": "hi"}, headers={"X-API-Key": "secret-key"})
            assert response.status_code == 200

    finally:
        # 恢复配置
        config.api_key = original_key


def test_stream_prevalidation_checks_prompt_plus_engine_budget(monkeypatch):
    """Regression: streaming pre-validation must reject
       ``len(prompt) + max_new_tokens > min(model.max_seq_len, engine.max_seq_len)``
       BEFORE the SSE starts, not just ``max_new_tokens >= model.max_seq_len``.

       A batched engine's KV window (``LLM_SERVING_MAX_SEQ_LEN``) can be smaller
       than ``model.max_seq_len``. A prompt that already eats most of that window
       passes the old token-count-only check, then
       ``ContinuousBatchingEngine.add_request`` raises ``ValueError`` inside the
       already-started SSE — an in-band ``Error:`` chunk in a 200 stream (the
    class this pre-validation exists to prevent). The non-streaming
       twin returns a clean 400 for the same request.
    """
    import llm.serving.routers.generate as gen

    class _FakeEngine:
        max_seq_len = 4  # KV window smaller than the model's 16

    class _FakeModel:
        max_seq_len = 16

    class _FakeBackend:
        engine = _FakeEngine()

    class _FakeService:
        # Shape mirrors ServingGenerationService: the engine lives on
        # ``backend.engine`` (an earlier ``service.engine`` fake masked the
        # dead-read SSR).
        model = _FakeModel()
        backend = _FakeBackend()
        tokenizer = StubTokenizer()  # 1 char -> 1 token

    monkeypatch.setattr(gen, "_require_generation_service", lambda: _FakeService())

    # 3 prompt tokens + 2 new tokens = 5 > budget 4 -> 400 pre-SSE.
    with pytest.raises(gen.APIError) as excinfo:
        gen._validate_generation_bounds("xyz", 2)
    assert excinfo.value.code == gen.ErrorCode.INVALID_REQUEST.value
    assert excinfo.value.status_code == 400
    assert "context window" in str(excinfo.value)

    # Fits: 3 prompt tokens + 1 new token = 4 <= budget 4 -> no raise.
    # (StubTokenizer.encode returns a fixed 3-token list regardless of text.)
    gen._validate_generation_bounds("xy", 1)

    # The model-level guard is unchanged: max_new_tokens >= model.max_seq_len.
    with pytest.raises(gen.APIError):
        gen._validate_generation_bounds("xy", 16)


def test_prevalidation_rejects_engineless_over_window_like_engine(monkeypatch):
    """Regression (superseded by):
    the eager (engine-less) backend used to SILENTLY tail-truncate over-window
    prompts — degrading to a ~1-token prompt (garbage output) once
    ``max_new_tokens`` approaches the window — and the validation used to
    skip the budget check to keep that silent truncation. Every backend (batched
    AND eager, stream AND non-stream) now rejects ``len(prompt) +
    max_new_tokens > window`` with the same 400, so the identical payload
    behaves uniformly regardless of ``generation_backend``."""
    import llm.serving.routers.generate as gen

    class _FakeModel:
        max_seq_len = 16

    class _FakeService:
        model = _FakeModel()
        backend = object()  # no ``engine`` attribute -> engine-less (eager)
        tokenizer = StubTokenizer()  # 1 char -> 1 token, fixed 3-token encode

    monkeypatch.setattr(gen, "_require_generation_service", lambda: _FakeService())

    # 3 tokens (StubTokenizer.encode fixed length) + 14 new tokens = 17 >
    # model window 16: now a 400 even for the engine-less backend.
    with pytest.raises(gen.APIError) as excinfo:
        gen._validate_generation_bounds("x" * 14, 14)
    assert excinfo.value.status_code == 400
    assert "context window" in str(excinfo.value)

    # Fits (3 + 12 = 15 <= 16): no raise.
    gen._validate_generation_bounds("x" * 12, 12)

    # The model-level guard (max_new_tokens >= model.max_seq_len) still fires.
    with pytest.raises(gen.APIError):
        gen._validate_generation_bounds("x" * 14, 16)


def test_nonstream_engineless_over_window_is_400(client):
    """The non-streaming route applies the same budget pre-check as streaming:
    an over-window prompt against the default eager
    backend is a clean 400, not a silent tail-truncated 200."""
    # StubTokenizer.encode -> fixed 3 tokens; 3 + 14 = 17 > model window 16.
    resp = client.post("/generate", json={"prompt": "hello world", "max_new_tokens": 14})
    assert resp.status_code == 400, resp.text
    assert "context window" in resp.text

    # A within-window request still succeeds on the eager backend.
    fine = client.post("/generate", json={"prompt": "hello", "max_new_tokens": 4})
    assert fine.status_code == 200, fine.text
    assert "generated_text" in fine.json()


def test_queue_full_precheck_is_honest_queue_full_503(monkeypatch):
    """a full waiting queue is rejected with a retryable
    ``queue_full`` 503 — NOT the misleading 'Model unavailable' the generic
    ``RuntimeError`` catch produced — and it fires before the SSE/threadpool
    work starts."""
    import llm.serving.routers.generate as gen
    from llm.serving.scheduler import Scheduler
    from llm.serving.schemas import RequestState, Sequence

    class _FakeModel:
        max_seq_len = 64

    class _FakeEngine:
        def __init__(self):
            self.scheduler = Scheduler(max_batch_size=2, max_waiting=1)
            self.scheduler.add_sequence(
                Sequence(request_id="r1", prompt="p", input_ids=[1], status=RequestState.WAITING, max_new_tokens=2)
            )

    class _FakeBackend:
        engine = _FakeEngine()

    class _FakeService:
        model = _FakeModel()
        backend = _FakeBackend()
        tokenizer = StubTokenizer()

    monkeypatch.setattr(gen, "_require_generation_service", lambda: _FakeService())

    with pytest.raises(gen.APIError) as excinfo:
        gen._validate_queue_has_capacity()
    assert excinfo.value.code == gen.ErrorCode.QUEUE_FULL.value
    assert excinfo.value.status_code == 503
    assert "queue is full" in excinfo.value.message
    assert excinfo.value.code != gen.ErrorCode.MODEL_UNAVAILABLE.value, (
        "queue-full must not be mislabelled as 'model unavailable'"
    )


def test_queue_full_handler_precedes_the_generic_runtime_error_handler():
    """`except QueueFullError` must come BEFORE `except RuntimeError` in the routes.

    `QueueFullError` subclasses `RuntimeError`, and BOTH map to HTTP 503 — so the
    body's `code` is the only signal telling a client whether retrying is
    worthwhile. If the generic handler came first, a full queue would be reported
    as "Model unavailable during generation", i.e. "give up" instead of "back off".

    Checked structurally on the source rather than by exercising the route: the
    routes are async and this suite has no asyncio runner configured, and a test
    that REPLAYED the handler chain would only be testing its own copy of the
    chain. The ordering in the real file is what matters.
    """
    import inspect
    from pathlib import Path

    import llm.serving.routers.generate as generate_router

    source = Path(inspect.getsourcefile(generate_router)).read_text(encoding="utf-8")

    # Every `except QueueFullError` must be followed (before any non-except line
    # at that indent) by an `except RuntimeError` further down, never the reverse.
    queue_positions = [index for index in range(len(source)) if source.startswith("except QueueFullError", index)]
    assert len(queue_positions) >= 2, f"expected the handler on both routes, found {len(queue_positions)}"

    for position in queue_positions:
        runtime_after = source.find("except RuntimeError", position)
        runtime_before = source.rfind("except RuntimeError", 0, position)
        assert runtime_after != -1, "no generic RuntimeError handler found after the QueueFullError one"
        # The QueueFullError handler must not sit after a runtime handler that
        # belongs to the same try block.
        assert runtime_before == -1 or source.count("except QueueFullError", runtime_before, position) == 0, (
            "a QueueFullError handler appears after a RuntimeError handler — the generic one would win"
        )

    # And both handlers must map to the QUEUE_FULL code, not MODEL_UNAVAILABLE.
    #
    # The handler BODY is delimited by the next ``except`` clause at the same
    # indentation, not by a fixed character window: a fixed window turns any
    # harmless reformatting (splitting the raise across lines to add arguments,
    # as adding retry guidance did) into a false failure while proving nothing
    # extra about the mapping itself.
    for position in queue_positions:
        following = [index for index in (source.find("except ", position + 1),) if index != -1]
        end = following[0] if following else len(source)
        block = source[position:end]
        assert "ErrorCode.QUEUE_FULL" in block, f"QueueFullError handler does not map to QUEUE_FULL: {block[:200]!r}"
        assert "ErrorCode.MODEL_UNAVAILABLE" not in block, (
            f"QueueFullError handler maps to MODEL_UNAVAILABLE: {block[:200]!r}"
        )


# --- max_completion_tokens (the current OpenAI spelling) --------------------


def test_max_completion_tokens_is_accepted_and_applied():
    """Modern clients send ``max_completion_tokens``; it must be honoured.

    OpenAI deprecated ``max_tokens`` in favour of ``max_completion_tokens`` — the
    SDK says so verbatim. Measured: ``langchain_openai.ChatOpenAI(max_tokens=8)``
    puts ``max_completion_tokens: 8`` on the wire. With only ``max_tokens``
    declared and ``extra="ignore"`` on the model, that field was dropped and the
    request ran with the default 50: a client asking for 8 tokens got 50, and on
    a short context a 400 complaining about a ``max_new_tokens`` it never sent.
    """
    from llm.serving.schemas import ChatCompletionRequest

    messages = [{"role": "user", "content": "hi"}]

    assert ChatCompletionRequest(messages=messages, max_completion_tokens=8).max_tokens == 8
    # The legacy spelling still works.
    assert ChatCompletionRequest(messages=messages, max_tokens=8).max_tokens == 8
    # When both are sent the current spelling wins.
    assert ChatCompletionRequest(messages=messages, max_tokens=99, max_completion_tokens=8).max_tokens == 8
    # Neither means the documented default.
    assert ChatCompletionRequest(messages=messages).max_tokens == 50


def test_max_completion_tokens_cannot_exceed_the_shared_bound():
    """The new spelling must not be a way around the 4096 cap."""
    from pydantic import ValidationError

    from llm.serving.schemas import ChatCompletionRequest

    with pytest.raises(ValidationError):
        ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], max_completion_tokens=999999)


@pytest.mark.slow
def test_the_endpoint_honours_max_completion_tokens(client):
    """End-to-end: the generated length must follow the NEW field name.

    This is the assertion a client actually cares about. Asking for 2 tokens
    through ``max_completion_tokens`` and getting the default 50 would fail here
    even though the schema-level test above passed, because the router could
    still read the wrong attribute.
    """
    messages = [{"role": "user", "content": "abc"}]
    legacy = client.post(
        "/v1/chat/completions",
        json={"model": "tiny", "messages": messages, "max_tokens": 2, "temperature": 0.0},
    )
    current = client.post(
        "/v1/chat/completions",
        json={"model": "tiny", "messages": messages, "max_completion_tokens": 2, "temperature": 0.0},
    )
    assert legacy.status_code == 200, legacy.text
    assert current.status_code == 200, current.text

    # The two spellings must mean the SAME thing. Comparing against the legacy
    # field rather than an absolute number keeps the test about the new field:
    # the char tokenizer's exact accounting (BOS, stop handling) is not the
    # subject here, and pinning it would make this fail for unrelated reasons.
    legacy_usage = legacy.json()["usage"]["completion_tokens"]
    current_usage = current.json()["usage"]["completion_tokens"]
    assert current_usage == legacy_usage, (
        f"max_completion_tokens=2 produced {current_usage} tokens but max_tokens=2 produced "
        f"{legacy_usage}; the new spelling is not reaching the generator"
    )
    # And it must actually bound the output, not be the default 50.
    assert current_usage < 50, f"max_completion_tokens=2 looks ignored; generated {current_usage} tokens"


@pytest.mark.quick
def test_generate_stream_sse_frames_split_multiline_payloads(monkeypatch):
    """A streamed chunk containing a newline must stay one SSE event.

    ``data: {payload}\\n\\n`` put the text after the newline on a bare line
    with no field prefix, so an SSE client (and the OpenAI helpers) dropped
    it: measuring the round trip showed ``"line1\\nline2"`` arriving as
    ``"line1"``. Per the SSE spec the payload is split into one ``data:``
    line per logical line and re-joined by the receiver with ``\\n``.
    """
    import asyncio
    from unittest.mock import MagicMock

    import llm.serving.routers.generate as generate_module
    from llm.serving.config import ServingConfig
    from llm.serving.schemas import GenerationRequest

    mock = MagicMock()
    mock.stream.return_value = iter(["line1\nline2", "tail"])
    monkeypatch.setattr(generate_module, "generation_service", mock)
    monkeypatch.setattr(generate_module, "inference_semaphore", None)
    monkeypatch.setattr(generate_module, "config", ServingConfig(request_timeout=30.0))

    async def _collect():
        return [
            chunk
            async for chunk in generate_module._sse_frames(
                generate_module._stream_generator(GenerationRequest(prompt="hi", max_new_tokens=5))
            )
        ]

    frames = asyncio.run(_collect())
    raw = "".join(frames)

    # Reconstruct what an SSE client sees: events are blank-line separated,
    # consecutive data lines in one event join with a newline.
    events: list[str] = []
    for block in raw.rstrip("\n").split("\n\n"):
        data_lines = [line.removeprefix("data: ") for line in block.split("\n") if line.startswith("data: ")]
        events.append("\n".join(data_lines))
    assert events[-1] == "[DONE]"
    assert "".join(events[:-1]) == "line1\nline2tail", f"SSE round trip lost text: {events!r}"


@pytest.mark.quick
def test_batch_generate_over_window_same_400_as_generate(client):
    """``/batch_generate`` must apply the same context-window pre-check as
    ``/generate``: without it an over-window batch row reached the eager
    backend, which silently tail-truncated the prompt and answered 200 while
    the identical single-prompt request got a clean 400."""
    # StubTokenizer.encode -> fixed 3 tokens; 3 + 14 = 17 > model window 16.
    payload = {"prompts": ["hello"], "max_new_tokens": 14}
    single = client.post("/generate", json={"prompt": "hello", "max_new_tokens": 14})
    batch = client.post("/batch_generate", json=payload)
    assert single.status_code == 400, single.text
    assert batch.status_code == 400, batch.text
    assert "context window" in batch.text
