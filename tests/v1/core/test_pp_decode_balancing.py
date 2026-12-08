# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP decode microbatching: with `pp_decode_balancing`, the scheduler keeps the
decode microbatches even.

With async scheduling and pipeline parallelism, a request decodes every
`pp_size` steps, so the decoding requests split into `pp_size` microbatches.
"""

from collections import defaultdict, deque

import pytest

from vllm.config import SchedulerConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.pp_utils import PPDecodeBalancer
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

# The token every step samples (the requests ignore EOS).
_TOKEN = 7


def _create_pp_scheduler(
    pp_size: int, pp_decode_balancing: bool, num_blocks: int = 1000, **kwargs
) -> AsyncScheduler:
    scheduler = create_scheduler(
        async_scheduling=True,
        num_blocks=num_blocks,
        block_size=16,
        max_num_batched_tokens=512,
        max_model_len=1024,
        # Prefill chunks leave budget for every decode, so an eligible decode
        # that is not scheduled was moved by the balancing.
        long_prefill_token_threshold=128,
        pp_decode_balancing=pp_decode_balancing,
        **kwargs,
    )
    assert isinstance(scheduler, AsyncScheduler)
    # Emulate PP at the scheduler level, as test_async_scheduler.py does:
    # pipeline_parallel_size > 1 requires that many visible GPUs.
    scheduler.decode_stagger = pp_size
    scheduler.use_pp = scheduler.skip_idle_steps = pp_size > 1
    scheduler.pp_decode_balancer = PPDecodeBalancer.create(scheduler, pp_size)
    return scheduler


class _PipelinedEngine:
    """EngineCore.step_with_batch_queue in miniature: up to pp_size + 1 steps
    in flight, the oldest one returned when the queue is full or nothing can
    be scheduled. A step samples one token for each request it runs that is
    not mid-prefill. Records, per step, the decoding requests, the decodes
    scheduled, the eligible decodes left out, the running prefill chunks left
    out and the preempted requests."""

    def __init__(self, scheduler: AsyncScheduler, pp_size: int):
        self.scheduler = scheduler
        self.queue_size = pp_size + 1
        self.in_flight: deque[tuple[SchedulerOutput, set[str]]] = deque()
        self.decoding: list[frozenset[str]] = []
        self.decodes: list[set[str]] = []
        self.deferred: list[set[str]] = []
        self.unscheduled_prefills: list[set[str]] = []
        self.preempted: list[set[str]] = []
        # Steps in which each request sampled a token.
        self.sample_steps: dict[str, list[int]] = defaultdict(list)

    def _schedule(self) -> None:
        scheduler = self.scheduler
        step = scheduler.current_step + 1  # schedule() advances it first.
        decoding = [
            r
            for r in scheduler.running
            if not r.is_prefill_chunk and not scheduler._needs_no_more_steps(r)
        ]
        eligible = {
            r.request_id for r in decoding if step >= r.next_decode_eligible_step
        }
        prefilling = {r.request_id for r in scheduler.running if r.is_prefill_chunk}
        output = scheduler.schedule()
        scheduled = set(output.num_scheduled_tokens)
        self.decoding.append(frozenset(r.request_id for r in decoding))
        self.decodes.append(self.decoding[-1] & scheduled)
        self.deferred.append(eligible - scheduled)
        self.unscheduled_prefills.append(prefilling - scheduled)
        self.preempted.append(set(output.preempted_req_ids or ()))
        sampling = {
            req_id
            for req_id in scheduled
            if not scheduler.requests[req_id].is_prefill_chunk
        }
        for req_id in sampling:
            self.sample_steps[req_id].append(step)
        self.in_flight.append((output, sampling))

    def _finish_oldest(self) -> None:
        output, sampling = self.in_flight.popleft()
        req_ids = list(output.num_scheduled_tokens)
        self.scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[[_TOKEN] if r in sampling else [] for r in req_ids],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )

    def run(self, arrivals: dict[int, list[Request]]) -> None:
        """Run to completion. `arrivals` maps a step to the requests added
        just before it is scheduled."""
        scheduler = self.scheduler
        for _ in range(10_000):
            if not arrivals and not scheduler.has_requests() and not self.in_flight:
                return
            for step in sorted(s for s in arrivals if s <= scheduler.current_step + 1):
                for request in arrivals.pop(step):
                    scheduler.add_request(request)
            if len(self.in_flight) < self.queue_size and scheduler.should_schedule():
                self._schedule()
            elif self.in_flight:
                self._finish_oldest()
            elif arrivals:
                # Idle until the next arrival.
                for request in arrivals.pop(min(arrivals)):
                    scheduler.add_request(request)
        raise AssertionError("engine loop did not converge")

    def longest_deferral_streak(self) -> int:
        streak: dict[str, int] = defaultdict(int)
        longest = 0
        for decodes, deferred in zip(self.decodes, self.deferred):
            for req_id in deferred:
                streak[req_id] += 1
                longest = max(longest, streak[req_id])
            for req_id in decodes:
                streak[req_id] = 0
        return longest

    def check_cadence(self, pp_size: int) -> None:
        """No request samples twice within pp_size steps: a non-last PP rank
        gets a step's sampled tokens pp_size steps later."""
        for req_id, steps in self.sample_steps.items():
            gaps = [b - a for a, b in zip(steps, steps[1:])]
            assert min(gaps, default=pp_size) >= pp_size, (req_id, steps)

    def check_even(self, pp_size: int) -> int:
        """Once the decoding requests stay the same for a full cycle, no step
        decodes more than an even share of them, which is what sets the
        pipeline's cycle time. With 2 microbatches the steps are then within
        1 of each other. Returns the number of steps checked."""
        checked = 0
        start = 0
        for end in range(1, len(self.decoding) + 1):
            if end < len(self.decoding) and self.decoding[end] == self.decoding[start]:
                continue
            num_decoding = len(self.decoding[start])
            counts = [len(d) for d in self.decodes[start + pp_size : end]]
            assert all(n <= cdiv(num_decoding, pp_size) for n in counts), (
                f"steps {start + pp_size + 1}-{end}: decodes {counts} "
                f"of {num_decoding} decoding requests"
            )
            if pp_size == 2 and counts:
                assert max(counts) - min(counts) <= 1, counts
            checked += len(counts)
            start = end
        return checked


def _run(
    pp_size: int,
    arrivals: dict[int, list[Request]],
    pp_decode_balancing: bool = SchedulerConfig.pp_decode_balancing,
) -> _PipelinedEngine:
    scheduler = _create_pp_scheduler(pp_size, pp_decode_balancing)
    engine = _PipelinedEngine(scheduler, pp_size)
    engine.run(arrivals)
    return engine


def _requests(name: str, n: int, prompt_len: int, max_tokens: int) -> list[Request]:
    return create_requests(
        n,
        prompt_len,
        max_tokens=max_tokens,
        ignore_eos=True,
        req_ids=[f"{name}{i}" for i in range(n)],
    )


@pytest.mark.parametrize(
    "pp_size,num_requests", [(1, 7), (2, 7), (2, 8), (4, 7), (4, 13)]
)
def test_decode_microbatches_stay_even(pp_size: int, num_requests: int):
    """Prompts prefilled in one step all join the same microbatch. When they
    are next eligible, the decodes beyond an even share move to the following
    steps; from then on every step decodes an even share. A no-op without
    microbatching (pp_size 1)."""
    max_tokens = 40
    requests = create_requests(
        num_requests, num_tokens=16, max_tokens=max_tokens, ignore_eos=True
    )
    engine = _run(pp_size, {1: requests}, pp_decode_balancing=True)

    assert all(len(r.output_token_ids) == max_tokens for r in requests)
    engine.check_cadence(pp_size)
    # The first decode step is an even share.
    first = next(i for i, decodes in enumerate(engine.decodes) if decodes)
    assert len(engine.decodes[first]) == cdiv(num_requests, pp_size)
    assert engine.check_even(pp_size) >= 4 * pp_size
    # A request moves at most once per step until it reaches a microbatch
    # below its share, so at most pp_size - 1 times in a row.
    assert engine.longest_deferral_streak() <= pp_size - 1
    if pp_size == 1:
        assert not any(engine.deferred)


@pytest.mark.parametrize("pp_size", [2, 3])
def test_joins_and_finishes_keep_decodes_even(pp_size: int):
    """Requests join at different steps, some after chunked prefills, and
    finish at different steps. Every request completes, keeps the PP cadence
    and is deferred at most twice in a row, and each step decodes an even
    share whenever the decoding requests stay the same for a full cycle."""
    short = _requests("short", 5, prompt_len=16, max_tokens=90)
    brief = _requests("brief", 2, prompt_len=24, max_tokens=6)
    # Longer than the 128-token chunk limit: each one's last chunk joins the
    # microbatch of the step that schedules it.
    long = _requests("long", 3, prompt_len=600, max_tokens=70)
    late = _requests("late", 2, prompt_len=40, max_tokens=50)
    arrivals = {1: short, 2: brief, 4: long[:2], 7: long[2:], 30: late}
    requests = short + brief + long + late
    engine = _run(pp_size, arrivals, pp_decode_balancing=True)

    assert all(len(r.output_token_ids) == r.max_tokens for r in requests)
    engine.check_cadence(pp_size)
    assert engine.longest_deferral_streak() <= 2
    assert engine.check_even(pp_size) >= 4 * pp_size


@pytest.mark.parametrize("long_first", [True, False])
def test_prefill_chunks_neither_capped_nor_counted(long_first: bool):
    """A chunked prefill runs while a burst decodes. Before or after the
    capped decodes in the running queue, its chunks run every step and take
    no decode slot, so the burst's first decode step decodes an even share of
    the burst."""
    pp_size = 2
    short = _requests("short", 6, prompt_len=16, max_tokens=20)
    long = _requests("long", 1, prompt_len=600, max_tokens=4)
    arrivals = {1: long + short if long_first else short + long}
    engine = _run(pp_size, arrivals, pp_decode_balancing=True)

    assert not any(engine.unscheduled_prefills)
    first = next(decodes for decodes in engine.decodes if decodes)
    assert len(first) == cdiv(len(short), pp_size)


def test_preempted_decode_frees_its_slot():
    """Priority preemption of a decode already scheduled in the step gives
    its slot back, so the step still decodes a full share."""
    pp_size = 2
    scheduler = _create_pp_scheduler(
        pp_size, pp_decode_balancing=True, num_blocks=8, scheduling_policy="priority"
    )
    low = _requests("low", 1, prompt_len=16, max_tokens=30)
    low[0].priority = 1
    high = _requests("high", 4, prompt_len=16, max_tokens=30)
    engine = _PipelinedEngine(scheduler, pp_size)
    # low0 prefills in step 1 and the others in step 3, so all five decode in
    # step 5. low0, scheduled first, is preempted when the KV cache runs out;
    # the share is cdiv(5, 2) = 3, and high3 waits for the next step.
    engine.run({1: low, 3: high})

    step5 = 4
    assert engine.preempted[step5] == {"low0"}
    assert engine.decodes[step5] == {"high0", "high1", "high2"}
    assert all(len(r.output_token_ids) == r.max_tokens for r in low + high)


@pytest.mark.parametrize("pp_size", [2, 4])
def test_off_by_default(pp_size: int):
    """Off by default: prompts prefilled in one step stay one microbatch, as
    without balancing. Each request samples in the prefill step and then every
    pp_size steps, and no eligible decode waits."""
    max_tokens = 10
    requests = create_requests(7, num_tokens=16, max_tokens=max_tokens, ignore_eos=True)
    engine = _run(pp_size, {1: requests})

    assert not any(engine.deferred)
    steps = [1 + i * pp_size for i in range(max_tokens)]
    assert all(engine.sample_steps[r.request_id] == steps for r in requests)
