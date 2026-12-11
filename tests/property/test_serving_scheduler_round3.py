"""Property tests for the serving scheduler's copy-on-read contract.

Bug (commit ``7c89bb2f``): ``Scheduler.schedule()`` returned ``self.running``
itself rather than a copy. A caller that mutated the result — ``schedule().clear()``
is the natural way to "take" the list — emptied the scheduler's internal state
and silently dropped every in-flight sequence.

The property: for any batch size / queue depth, the returned list behaves like a
snapshot. Mutating it must never change what the scheduler holds, and it must
contain exactly the promoted sequences.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from llm.serving.scheduler import Scheduler
from llm.serving.schemas import RequestState, Sequence


def _sequence(index: int) -> Sequence:
    return Sequence(request_id=f"r{index}", prompt="p", input_ids=[1, 2, 3], max_new_tokens=4)


@settings(max_examples=40, deadline=None)
@given(
    max_batch_size=st.integers(min_value=1, max_value=6),
    waiting=st.integers(min_value=0, max_value=8),
)
def test_schedule_returns_a_snapshot_not_the_internal_list(max_batch_size: int, waiting: int) -> None:
    scheduler = Scheduler(max_batch_size=max_batch_size)
    for index in range(waiting):
        scheduler.add_sequence(_sequence(index))

    scheduled = scheduler.schedule()
    assert len(scheduled) == min(waiting, max_batch_size)
    assert all(sequence.status == RequestState.RUNNING for sequence in scheduled)

    internal_before = list(scheduler.running)
    scheduled.clear()
    assert scheduler.running == internal_before, "mutating the schedule() result changed scheduler state"

    # A second call is still consistent with the untouched internal list.
    assert scheduler.schedule() == internal_before
