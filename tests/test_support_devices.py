"""Behavioral tests for shared GPU device selection helpers."""

import torch

from tests.support import devices


def _pin_vram(monkeypatch, per_device_mb: dict[int, int]) -> None:
    """Make every device helper see one fixed VRAM reading.

    Several helpers in this module re-read ``mem_get_info`` on each call, and
    the suite runs on a shared host where another job changes free VRAM between
    two calls. Assertions that compare two live calls therefore depend on the
    hardware holding still — which it does not. Pinning the reading makes each
    test check the RELATION it is about (inventory, fallback, ordering) instead
    of the machine's idle state.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(per_device_mb))
    monkeypatch.setattr(devices, "_free_memory", lambda index: per_device_mb[index] * 1024**2)


def _unpin_cuda(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_cuda_device_inventory_is_consistent(monkeypatch):
    """``cuda_device_count`` / ``cuda_usable`` / ``all_gpu_devices`` agree.

    Asserted under a pinned reading: three of these helpers each sample VRAM
    independently, so on a busy host they can legitimately see different moments
    and disagree without anything being broken.
    """
    _pin_vram(monkeypatch, {0: 9000, 1: 6000, 2: 3000})
    gpu_devices = devices.all_gpu_devices()

    assert devices.cuda_device_count() == len(gpu_devices) == 3
    assert devices.cuda_usable() is bool(gpu_devices)
    assert len(gpu_devices) == len(set(gpu_devices))
    assert all(device.type == "cuda" for device in gpu_devices)
    assert all(devices.cuda_usable(device) for device in gpu_devices)
    # A device below the floor is not "usable" — otherwise the assertions above
    # would hold for a helper that never filtered anything.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(devices, "_free_memory", lambda index: {0: 9000, 1: 6000, 2: 3000, 3: 1}[index] * 1024**2)
    assert len(devices.all_gpu_devices()) == 3
    assert devices.cuda_usable(3) is False


def test_all_devices_falls_back_to_cpu(monkeypatch):
    """With no usable GPU, ``all_devices`` must yield exactly CPU.

    Both branches are pinned. The GPU branch used to compare two LIVE calls, so
    it failed whenever a concurrent job took the last free card between them —
    the same defect fixed in ``test_device_strings_match_device_objects``, left
    behind here.
    """
    _pin_vram(monkeypatch, {0: 9000, 1: 6000})
    assert devices.all_devices() == devices.all_gpu_devices()
    assert [str(d) for d in devices.all_devices()] == ["cuda:0", "cuda:1"]

    _unpin_cuda(monkeypatch)
    assert devices.all_devices() == [torch.device("cpu")]


def test_device_strings_match_device_objects(monkeypatch):
    """``cuda_device_strings`` must be the string form of ``all_gpu_devices``.

    Compared under a FIXED VRAM reading, because two live calls sample at two
    different moments: on a shared host another job moves free VRAM between
    them, the sort order legitimately changes, and the comparison fails without
    anything being wrong. That is what made this test fail only while a GPU job
    was running — it asserted a property of the hardware (free VRAM is stable
    across two calls) that the repo does not promise.

    What IS promised is that both helpers agree given the same readings, so the
    reading is pinned here.
    """
    per_device_mb = {0: 9000, 1: 5000, 2: 7000}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(per_device_mb))
    monkeypatch.setattr(devices, "_free_memory", lambda index: per_device_mb[index] * 1024**2)

    strings = devices.cuda_device_strings()
    objects = devices.all_gpu_devices()
    assert strings == [str(device) for device in objects]
    # Ordering is the VRAM-descending one, so the assertion is not vacuous.
    assert strings == ["cuda:0", "cuda:2", "cuda:1"]


def test_free_vram_ordering_comes_from_one_sampling_sweep():
    """The reported order must describe ONE moment, not a per-comparison resample.

    The old implementation filtered with one ``mem_get_info`` sweep and then
    re-read VRAM inside the sort key, so on a busy host the order could mix
    readings taken at different times. Two invocations then disagreed even
    though both "return the devices sorted by free VRAM" — this test failed
    only while another GPU job was running, which is the worst kind of
    flake. Pinning the number of reads catches the resampling directly,
    instead of hoping a race happens to show up.
    """
    if not torch.cuda.is_available():
        return
    n_devices = torch.cuda.device_count()
    calls: list[int] = []

    def counting_free(index: int) -> int | None:
        calls.append(index)
        return 8 * 1024**3

    original = devices._free_memory
    devices._free_memory = counting_free
    try:
        result = devices.all_gpu_devices()
    finally:
        devices._free_memory = original

    assert len(result) == n_devices
    assert len(calls) == n_devices, (
        f"expected one VRAM read per device ({n_devices}), got {len(calls)} — "
        "the sort is re-sampling instead of using a single snapshot"
    )


def test_default_device_is_usable_or_cpu():
    gpu_devices = devices.all_gpu_devices()

    if gpu_devices:
        assert devices.DEFAULT_DEVICE in gpu_devices
        assert devices.cuda_usable(devices.DEFAULT_DEVICE)
    else:
        assert torch.device("cpu") == devices.DEFAULT_DEVICE


def test_cached_device_lists_match_dynamic_inventory():
    """Cached device lists must only reference currently-visible devices.

    ``ALL_GPU_DEVICES`` / ``ALL_DEVICES`` are deliberately cached at import
    time: pytest parametrize decorators must see a fixed list when modules
    are collected, long before any test executes.  The reusable GPU set is
    filtered by *free VRAM*, which fluctuates on shared GPU hosts — other
    suite runs or processes can push a GPU below the ``MIN_FREE_VRAM_BYTES``
    floor at import and release it by test time (or vice versa).  So the
    cached snapshot is not guaranteed equal to the live, VRAM-filtered view.

    What *is* a stable invariant is that the cache never references a device
    that is not currently visible to torch: the visible device count only
    changes with ``CUDA_VISIBLE_DEVICES``, which the test process does not
    mutate.  A phantom entry (e.g. a stale index after a renumber) is a real
    defect we must catch.
    """
    # "Visible" mirrors the helpers' own semantics: CUDA only when
    # torch reports it available (a box where device_count() > 0 but
    # is_available() is False — e.g. a container with a half-initialised
    # driver — must be treated as GPU-less), and the documented CPU
    # fallback otherwise. Using device_count() alone would call a fresh
    # CUDA device "visible" while all_devices() falls back to CPU, making
    # this invariant fail spuriously on broken-CUDA or pure-CPU boxes.
    visible = {f"cuda:{index}" for index in range(torch.cuda.device_count())} if torch.cuda.is_available() else set()
    if not visible:
        visible = {"cpu"}

    assert set(devices.ALL_GPU_DEVICES) <= visible
    # ALL_DEVICES is exactly ALL_GPU_DEVICES, or the documented CPU fallback.
    if devices.ALL_GPU_DEVICES:
        assert devices.ALL_DEVICES == devices.ALL_GPU_DEVICES
    else:
        assert devices.ALL_DEVICES == ["cpu"]
    # Dynamic views also only reference visible devices.
    assert set(devices.cuda_device_strings()) <= visible
    assert {str(device) for device in devices.all_devices()} <= visible


def test_min_free_vram_threshold_is_engine_aligned():
    """The test VRAM floor must match the engine's _cuda_usable guard."""
    from llm.training.core.engine import _MIN_FREE_VRAM_BYTES as ENGINE_MIN_FREE_VRAM

    assert devices.MIN_FREE_VRAM_BYTES == ENGINE_MIN_FREE_VRAM


def _fake_cuda(monkeypatch, device_count, free_bytes_map):
    """Stub CUDA so tests can reason about VRAM thresholds without a GPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: device_count > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: device_count)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _mem_get_info(index):
        return free_bytes_map.get(index, 0), 0

    monkeypatch.setattr(torch.cuda, "mem_get_info", _mem_get_info)
    # _free_memory lives in devices but delegates to torch.cuda.mem_get_info.
    monkeypatch.setattr(devices, "_free_memory", lambda index: _mem_get_info(index)[0])


def test_threshold_excludes_low_vram_devices(monkeypatch):
    # device 0: 256 MiB free (< 512 MiB floor), device 1: 1 GiB free (>= floor)
    _fake_cuda(monkeypatch, device_count=2, free_bytes_map={0: 256 << 20, 1: 1 << 30})

    assert devices.cuda_device_count() == 1
    assert devices.all_gpu_devices() == [torch.device("cuda:1")]
    assert devices.cuda_usable() is True
    assert devices.cuda_usable(torch.device("cuda:0")) is False
    assert devices.cuda_usable(torch.device("cuda:1")) is True


def test_threshold_defaults_to_cpu_when_all_low_vram(monkeypatch):
    _fake_cuda(monkeypatch, device_count=2, free_bytes_map={0: 100 << 20, 1: 200 << 20})

    assert devices.cuda_device_count() == 0
    assert devices.all_gpu_devices() == []
    assert devices.cuda_usable() is False
    assert devices._default_device() == torch.device("cpu")


def test_default_device_prefers_most_free_vram(monkeypatch):
    _fake_cuda(monkeypatch, device_count=3, free_bytes_map={0: 1 << 30, 1: 4 << 30, 2: 2 << 30})

    # device 1 has the most free VRAM -> picked as DEFAULT_DEVICE.
    assert devices._default_device() == torch.device("cuda:1")


def test_default_device_tie_prefers_lower_index(monkeypatch):
    _fake_cuda(monkeypatch, device_count=2, free_bytes_map={0: 2 << 30, 1: 2 << 30})

    assert devices._default_device() == torch.device("cuda:0")


def test_multi_gpu_devices_sorted_by_vram_desc(monkeypatch):
    """all_gpu_devices() returns devices sorted by free VRAM descending."""
    _fake_cuda(
        monkeypatch,
        device_count=3,
        free_bytes_map={0: 1 << 30, 1: 4 << 30, 2: 2 << 30},
    )

    result = devices.all_gpu_devices()
    assert result == [torch.device("cuda:1"), torch.device("cuda:2"), torch.device("cuda:0")]


def test_multi_gpu_devices_alias_matches_all_gpu_devices(monkeypatch):
    """multi_gpu_devices() is a named alias for all_gpu_devices()."""
    _fake_cuda(monkeypatch, device_count=2, free_bytes_map={0: 1 << 30, 1: 2 << 30})

    assert devices.multi_gpu_devices() == devices.all_gpu_devices()


def test_select_gpus_by_free_vram_limits_count(monkeypatch):
    """select_gpus_by_free_vram(n) returns at most n devices, fattest first."""
    _fake_cuda(
        monkeypatch,
        device_count=4,
        free_bytes_map={0: 2 << 30, 1: 4 << 30, 2: 3 << 30, 3: 1 << 30},
    )

    top2 = devices.select_gpus_by_free_vram(max_gpus=2)
    assert top2 == [torch.device("cuda:1"), torch.device("cuda:2")]
    assert len(top2) == 2

    # None -> all devices.
    all_devs = devices.select_gpus_by_free_vram()
    assert all_devs == devices.all_gpu_devices()


def test_gpu_vram_info_returns_sorted_pairs(monkeypatch):
    """gpu_vram_info() returns (index, free_bytes) pairs sorted by VRAM desc."""
    _fake_cuda(
        monkeypatch,
        device_count=3,
        free_bytes_map={0: 1 << 30, 1: 4 << 30, 2: 2 << 30},
    )

    info = devices.gpu_vram_info()
    assert info == [(1, 4 << 30), (2, 2 << 30), (0, 1 << 30)]


def test_multi_device_fixture_uses_dynamic_lookup(monkeypatch):
    """The multi_device fixture calls the dynamic function, not a cached snapshot."""
    _fake_cuda(monkeypatch, device_count=2, free_bytes_map={0: 2 << 30, 1: 3 << 30})

    # Simulate VRAM dropping between import and test time.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx: (0, 0) if idx == 1 else (2 << 30, 0))
    monkeypatch.setattr(devices, "_free_memory", lambda idx: 0 if idx == 1 else (2 << 30))

    # Dynamic call should reflect the drop; only cuda:0 remains usable.
    dynamic = devices.all_gpu_devices()
    assert dynamic == [torch.device("cuda:0")]


# --- the parametrize collection contract and the runtime VRAM guard --------
#
# ``ALL_DEVICES`` feeds ``@pytest.mark.parametrize("device", ...)``, so it must
# produce the SAME ids in every process. It used to be derived from free VRAM,
# which changes while the suite runs: under pytest-xdist each worker imported
# the module at a different moment and collected a different set, so the whole
# run aborted with "Different tests were collected between gw0 and gw1" before
# executing a single test. The list now comes from device_count() and the VRAM
# question is answered when a test runs.


def test_the_parametrize_list_does_not_depend_on_free_vram(monkeypatch):
    """A starved device must still be COLLECTED; it is skipped later instead.

    If collection filtered on free memory, two processes reading different
    values would collect different ids — the exact xdist failure this contract
    exists to prevent.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    # Device 0 has plenty; device 1 has almost nothing.
    monkeypatch.setattr(devices, "_free_memory", lambda index: 10 if index else 10**12)

    collected = devices._collectable_gpu_devices()

    assert collected == ["cuda:0", "cuda:1"], (
        f"collection must list every VISIBLE device regardless of free VRAM, got {collected}"
    )


def test_the_parametrize_list_is_empty_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert devices._collectable_gpu_devices() == []


def test_the_parametrize_list_survives_an_unqueryable_device(monkeypatch):
    """A driver error during collection must not fail the module import."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _boom():
        raise RuntimeError("CUDA driver exploded")

    monkeypatch.setattr(torch.cuda, "device_count", _boom)

    assert devices._collectable_gpu_devices() == []


def test_the_runtime_guard_reads_a_fresh_reading(monkeypatch):
    """The guard must consult the CURRENT free memory, not the import-time value.

    That is the whole point of moving the VRAM question out of collection: a
    card that was fat at import and is starved when the test runs has to skip.
    """
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (100 * 1024**2, 80 * 1024**3))

    free = devices.runtime_free_bytes("cuda:0")

    assert free == 100 * 1024**2
    assert free < devices.MIN_FREE_VRAM_BYTES, "the fixture must be below the floor for this to test anything"


def test_a_cpu_parameter_never_queries_the_driver():
    """``cpu`` must not touch CUDA at all."""
    assert devices.runtime_free_bytes("cpu") is None


def test_an_unparsable_device_string_is_not_a_gpu():
    assert devices.runtime_free_bytes("cuda:notanumber") is None
