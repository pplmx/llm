import os

# NLTK >= 3.10 installs a meta-path finder that blocks imports from the
# current working directory.  Since our venv lives inside the project root,
# every site-packages module is treated as a "CWD import" and blocked.
# Disable the check in tests — it's a sandbox artifact, not a real risk.
# Must be set before nltk is first imported (happens via pytest.importorskip).
os.environ.setdefault("NLTK_DISABLE_IMPORT_SECURITY", "1")

# Force a wide help width BEFORE any typer/rich import anywhere below. typer
# bakes rich ``MAX_WIDTH`` from ``TERMINAL_WIDTH`` the instant ``typer.rich_utils``
# is imported (conftest/test-module import-time), well before ``pytest_configure``
# runs — so this must come at the very top, before the ``llm`` imports, to keep
# the CI runner's narrow ambient value from baking a truncated help width.
os.environ["TERMINAL_WIDTH"] = "120"
os.environ["COLUMNS"] = "120"
os.environ["LINES"] = "40"

import pytest
import torch

from llm.models.decoder import DecoderModel
from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer
from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig
from tests.support.corpus import DEFAULT_INFERENCE_CORPUS
from tests.support.devices import all_gpu_devices as get_all_gpu_devices
from tests.support.devices import (
    cuda_device_count,
    cuda_device_strings,
    cuda_usable,
)
from tests.support.devices import multi_gpu_devices as get_multi_gpu_devices
from tests.support.tokenizers import LineTokenizer, StubTokenizer


def pytest_configure(config):
    """Configure custom markers based on GPU availability.

    Markers are always registered (so static ``@pytest.mark.need_gpu`` decorators
    don't trigger warnings), but auto-skip logic in ``pytest_collection_modifyitems``
    enforces the actual GPU count at collection time.
    """
    config.addinivalue_line("markers", "need_gpu(n): tests that require at least n GPUs")
    config.addinivalue_line("markers", "gpu: tests that require at least 1 GPU")
    config.addinivalue_line("markers", "multi_gpu: tests that require multiple GPUs (2+)")
    config.addinivalue_line("markers", "full_cluster: tests that require 8 GPUs")

    # Force a wide help width for the WHOLE session (not per-test). typer bakes
    # its rich ``MAX_WIDTH`` from the ``TERMINAL_WIDTH`` env var the first time
    # ``typer.rich_utils`` is imported — which happens during COLLECTION, before
    # any per-test autouse fixture runs. A narrow ``TERMINAL_WIDTH`` in the CI
    # env therefore truncates every ``--help`` option name (``--model``,
    # ``--host``, ``--task`` vanish), failing the CLI/Serving help tests; a
    # per-test monkeypatch is too late to change the already-baked width.
    # Setting it here, before collection, bakes it wide and persists it in
    # os.environ so ``subprocess.run(..., env=None)`` module-entry tests inherit
    # it too.
    os.environ["TERMINAL_WIDTH"] = "120"
    os.environ["COLUMNS"] = "120"
    os.environ["LINES"] = "40"


def pytest_collection_modifyitems(config, items):
    """Automatically skip tests based on GPU availability.

    Uses :func:`cuda_usable` from ``tests.support.devices`` so that GPUs
    reported as ``is_available()`` but with 0 free VRAM (common in CI)
    are correctly treated as unusable.
    """
    gpu_count = cuda_device_count()
    _ = config  # config is required by pytest but we only need gpu_count

    for item in items:
        # Every GPU-requiring marker auto-skips when there aren't enough
        # usable GPUs (count via cuda_device_count — visible AND enough VRAM).
        # This is the single consistent home for GPU handling, so a CPU-only
        # host (CI or a developer laptop) reliably skips these instead of
        # failing or hanging.
        #
        # need_gpu(n): explicit required count
        need_gpu_marker = item.get_closest_marker("need_gpu")
        if need_gpu_marker:
            required_gpus = need_gpu_marker.args[0] if need_gpu_marker.args else 1
            if gpu_count < required_gpus:
                item.add_marker(pytest.mark.skip(f"需要 {required_gpus} GPU, 当前 {gpu_count}"))
        # gpu: requires >= 1 usable GPU
        elif item.get_closest_marker("gpu") and gpu_count < 1:
            item.add_marker(pytest.mark.skip("需要至少 1 个 GPU, 当前 0"))
        # multi_gpu: requires >= 2 usable GPUs
        elif item.get_closest_marker("multi_gpu") and gpu_count < 2:
            item.add_marker(pytest.mark.skip(f"需要至少 2 个 GPU, 当前 {gpu_count}"))
        # full_cluster: requires 8 GPUs (not mutually exclusive with need_gpu)
        if item.get_closest_marker("full_cluster") and gpu_count < 8:
            item.add_marker(pytest.mark.skip(f"需要 8 GPU, 当前 {gpu_count}"))


def _pick_gpu() -> torch.device:
    """Pick a GPU device, distributing across workers when under pytest-xdist.

    When running with ``pytest -n <N>``, each worker process auto-selects a
    different GPU via ``PYTEST_XDIST_WORKER`` (set by xdist per process).
    Without xdist (or on the master process), prefers the GPU with the most
    free memory (re-queried at fixture time, not cached at import).
    Falls back to ``cpu`` when no GPU is allocatable.

    Uses :func:`cuda_usable` so that GPUs visible-but-OOM are skipped.
    The GPU list is already sorted by free VRAM (descending) by
    :func:`all_gpu_devices`, so the first element is always the current
    fattest GPU.
    """
    gpu_devices = get_all_gpu_devices()
    if not gpu_devices:
        return torch.device("cpu")

    worker = os.environ.get("PYTEST_XDIST_WORKER", "master")
    worker_index = int(worker.replace("gw", "")) if worker != "master" else 0
    return gpu_devices[worker_index % len(gpu_devices)]


@pytest.fixture(scope="session")
def device():
    """Returns a single GPU device (distributed across workers under xdist), else cpu.

    This fixture prioritises GPU: when CUDA is usable it returns the first
    GPU (or a worker-specific GPU under pytest-xdist).  Tests that need
    **all** available GPUs should use the ``all_gpu_devices`` fixture instead.
    """
    return _pick_gpu()


@pytest.fixture(scope="session")
def gpu_count():
    """Returns the number of **usable** GPUs (0 if CUDA is visible-but-OOM)."""
    return cuda_device_count()


@pytest.fixture(scope="session")
def cuda_available():
    """Returns True if CUDA is available and usable."""
    return cuda_usable()


@pytest.fixture(scope="session")
def all_gpu_devices():
    """Returns a list of all usable GPU devices sorted by free VRAM (descending).

    Prioritises GPU usage — when CUDA is available this returns every GPU
    device, with the fattest GPU (most free VRAM) first.  When CUDA is not
    usable, returns an empty list.  Tests that want to leverage multiple GPUs
    (distributed training, sharding, etc.) should use this fixture and skip
    if the list is empty.

    Example::

        def test_distributed(all_gpu_devices):
            if len(all_gpu_devices) < 2:
                pytest.skip("Need at least 2 GPUs")
    """
    return get_all_gpu_devices()


@pytest.fixture(scope="session")
def multi_device():
    """Returns all usable GPU devices sorted by free VRAM (descending).

    This is an alias for ``all_gpu_devices`` with a name that signals the
    intent of multi-GPU utilisation.  When multiple GPUs are available,
    every device is returned (fattest first) so tests can distribute
    workloads across them.  Tests that need at least *n* GPUs should
    check the list length and ``pytest.skip`` otherwise.

    Example::

        def test_ddp(multi_device):
            if len(multi_device) < 2:
                pytest.skip("Need at least 2 GPUs for DDP")
    """
    return get_multi_gpu_devices()


@pytest.fixture(scope="session")
def multi_gpu_device_strings():
    """Returns ``["cuda:1", "cuda:0", …]`` for every usable GPU, sorted by free VRAM (descending).

    Convenience alias for tests that parametrize on device *strings* and
    want to exercise every available GPU rather than just the default.
    Calls ``cuda_device_strings()`` dynamically so the result reflects
    current VRAM state rather than a stale import-time snapshot.
    """
    return cuda_device_strings()


@pytest.fixture(scope="session")
def all_devices():
    """Returns all testable devices, GPU-first.

    If CUDA is usable, returns ``[cuda:0, cuda:1, …]`` — every GPU,
    sorted by free VRAM (fattest first).  If CUDA is not usable,
    returns ``[cpu]``.

    Tests that should run on **all** available devices (GPU preferred)
    should parametrise on this fixture::

        @pytest.mark.parametrize("device", <all_devices>)
    """
    devices = get_all_gpu_devices()
    return devices or [torch.device("cpu")]


@pytest.fixture(autouse=True)
def reset_torch_seed():
    """Reset torch random seed before each test to ensure reproducibility.

    Only seeds CUDA when it is *usable* (not just visible), avoiding
    ``AcceleratorError`` on GPUs that report as available but have 0 VRAM.
    """
    torch.manual_seed(42)
    if cuda_usable():
        torch.cuda.manual_seed_all(42)
    yield
    torch.manual_seed(42)
    if cuda_usable():
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def tiny_config():
    """Provides a minimal configuration for fast unit testing."""
    return Config(
        model=ModelConfig(vocab_size=100, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=10),
        optimization=OptimizationConfig(use_compile=False, use_amp=False),
    )


@pytest.fixture
def tiny_model(tiny_config, device):
    """Provides a minimal DecoderModel instance on the appropriate device."""
    return DecoderModel(
        vocab_size=tiny_config.model.vocab_size,
        hidden_size=tiny_config.model.hidden_size,
        num_layers=tiny_config.model.num_layers,
        num_heads=tiny_config.model.num_heads,
        max_seq_len=tiny_config.model.max_seq_len,
        device=device,
    )


@pytest.fixture
def stub_tokenizer():
    """Minimal tokenizer for generation/serving tests."""
    return StubTokenizer()


@pytest.fixture
def line_tokenizer():
    """Ord-based tokenizer for streaming tests outside tests/data/."""
    return LineTokenizer()


@pytest.fixture
def model_and_tokenizer(device):
    """Real character tokenizer + small decoder for inference tests."""
    tokenizer = SimpleCharacterTokenizer(DEFAULT_INFERENCE_CORPUS)
    model = DecoderModel(
        vocab_size=tokenizer.vocab_size,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=64,
        device=device,
    )
    return model, tokenizer


# --- runtime VRAM guard for device-parametrised tests -----------------------
#
# ``ALL_DEVICES`` (tests/support/devices.py) deliberately lists every VISIBLE
# CUDA device rather than only the ones with free VRAM, because a parameter list
# derived from free memory differs between xdist workers and aborts collection
# with "Different tests were collected between gw0 and gw1". The trade-off is
# that a test parametrised on a device which has since run dry would now OOM
# instead of being filtered out at collection time. This hook closes that gap at
# the moment the test runs: the parameter is inspected, the device's free VRAM
# is read fresh, and a starving device produces a SKIP rather than a crashed
# worker.
#
# Only GPU parameters are affected; a ``cpu`` parameter always runs.


def _free_vram_bytes(device_string: str) -> int | None:
    """Free bytes on ``cuda:N``, or ``None`` when it cannot be queried."""
    try:
        index = int(device_string.split(":", 1)[1])
        free, _ = torch.cuda.mem_get_info(index)
        return free
    except ValueError, IndexError, RuntimeError, torch.AcceleratorError:
        return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Skip a GPU-parametrised test when its device is out of memory."""
    from tests.support.devices import MIN_FREE_VRAM_BYTES

    for name in ("device", "devices"):
        value = getattr(item, "callspec", None)
        if value is None or name not in value.params:
            continue
        params = value.params[name]
        candidates = params if isinstance(params, (list, tuple)) else [params]
        for candidate in candidates:
            text = str(candidate)
            if not text.startswith("cuda"):
                continue
            free = _free_vram_bytes(text)
            if free is not None and free < MIN_FREE_VRAM_BYTES:
                pytest.skip(
                    f"{text} has only {free // 1024**2} MiB free, below the {MIN_FREE_VRAM_BYTES // 1024**2} MiB floor"
                )
