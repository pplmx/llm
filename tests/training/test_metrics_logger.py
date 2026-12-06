"""``MetricsLogger``'s formatting and its rank-0 / empty-logs guards.

The callback is constructed in several e2e suites but its own behaviour — what
it writes, and when it writes nothing — was never asserted. The formatting branch
matters because ``:.4f`` on a non-numeric value raises, and the guards matter
because a non-zero rank logging metrics would duplicate every line once per rank.
"""

from __future__ import annotations

import logging

from llm.training.core.callbacks import MetricsLogger


class _Engine:
    def __init__(self, rank: int, logger: logging.Logger) -> None:
        self.rank = rank
        self.logger = logger


def _callback(rank: int) -> MetricsLogger:
    """A callback whose engine is attached the supported way (``set_engine``)."""
    callback = MetricsLogger()
    callback.set_engine(_Engine(rank=rank, logger=_logger()))
    return callback


def _logger() -> logging.Logger:
    return logging.getLogger("test-metrics-logger")


def test_numeric_metrics_are_formatted_to_four_places(caplog):
    """Floats get ``:.4f``; the trailing separator is stripped."""
    callback = _callback(0)

    with caplog.at_level(logging.INFO, logger="test-metrics-logger"):
        callback.on_epoch_end(0, {"loss": 0.123456, "acc": 1})

    message = caplog.records[-1].getMessage()
    assert "loss: 0.1235" in message, message
    assert "acc: 1.0000" in message, message
    assert not message.endswith("|"), f"the separator was not stripped: {message!r}"
    assert message.startswith("Epoch 1 Metrics:"), "epochs are 1-based in the log line"


def test_non_numeric_metrics_are_printed_verbatim(caplog):
    """A string metric must not hit the float format (which would raise)."""
    callback = _callback(0)

    with caplog.at_level(logging.INFO, logger="test-metrics-logger"):
        callback.on_epoch_end(2, {"stage": "warmup"})

    message = caplog.records[-1].getMessage()
    assert "stage: warmup" in message, message
    assert message.startswith("Epoch 3 Metrics:"), message


def test_a_non_zero_rank_logs_nothing(caplog):
    """Every rank would otherwise duplicate the same line."""
    callback = _callback(1)

    with caplog.at_level(logging.INFO, logger="test-metrics-logger"):
        callback.on_epoch_end(0, {"loss": 0.5})

    assert not caplog.records, f"rank 1 logged: {[r.getMessage() for r in caplog.records]}"


def test_empty_or_missing_logs_log_nothing(caplog):
    """``None`` and ``{}`` both mean "no metrics this epoch"."""
    callback = _callback(0)

    with caplog.at_level(logging.INFO, logger="test-metrics-logger"):
        callback.on_epoch_end(0, None)
        callback.on_epoch_end(0, {})

    assert not caplog.records, f"empty logs produced records: {[r.getMessage() for r in caplog.records]}"
