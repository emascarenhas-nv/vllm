# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler


class PPMicrobatchCap:
    """Caps each PP step's token budget at the uncached prefill backlog /
    pp_size (at least `min_tokens`) plus running decode tokens, so a light
    prefill load is split into chunks that fill every pipeline stage."""

    def __init__(self, scheduler: "Scheduler", pp_size: int, min_tokens: int):
        self.scheduler = scheduler
        self.pp_size = pp_size
        self.min_tokens = min_tokens

    @classmethod
    def create(cls, scheduler: "Scheduler", pp_size: int) -> "PPMicrobatchCap | None":
        """None without PP, when disabled, or when prefills can't be freely
        chunked."""
        config = scheduler.scheduler_config
        if (
            pp_size == 1
            or not config.pp_microbatch_min_tokens
            or not config.enable_chunked_prefill
            or config.disable_chunked_mm_input
            or scheduler.need_mamba_block_aligned_split
        ):
            return None
        return cls(scheduler, pp_size, config.pp_microbatch_min_tokens)

    def apply(self, budget: int) -> int:
        scheduler = self.scheduler
        waiting_queues = (
            scheduler.kv_holding_waiting,
            scheduler.waiting,
            scheduler.async_kv_waiting,
        )
        # Parked async KV loads are counted with the waiting requests.
        prefill = sum(
            max(0, request.num_tokens - request.num_computed_tokens)
            for request in scheduler._inflight_prefills
            if request.status == RequestStatus.RUNNING
        )
        if not prefill and not any(waiting_queues):
            return budget  # No prefill to split.
        decode = sum(
            1 + len(request.spec_token_ids)
            for request in scheduler.running
            if request.num_computed_tokens >= request.num_prompt_tokens
            and not scheduler._needs_no_more_steps(request)
        )
        num_prefill_tokens = scheduler.prefill_estimator.num_prefill_tokens
        for request in itertools.chain(*waiting_queues):
            if prefill >= budget * self.pp_size:
                break  # cap already at the full budget
            prefill += num_prefill_tokens(request)
        # num_prefill_lookahead: the MTP lookahead reservation must leave a token.
        cap = max(
            self.min_tokens,
            scheduler.num_prefill_lookahead,
            cdiv(prefill, self.pp_size),
        )
        return min(budget, cap + decode)


class PPDecodeBalancer:
    """Keeps the PP decode microbatches even (`pp_decode_balancing`).

    A request decodes every `decode_stagger` steps, so the decoding requests
    form that many microbatches, whose sizes otherwise change only as requests
    join or finish. A step decodes at most an even share of the decoding
    requests; the rest wait one step and join the next microbatch. Waiting is
    safe: non-last PP ranks apply a step's sampled tokens `decode_stagger`
    steps later whether or not the request runs then."""

    def __init__(self, scheduler: "Scheduler", decode_stagger: int):
        self.scheduler = scheduler
        self.decode_stagger = decode_stagger

    @classmethod
    def create(
        cls, scheduler: "Scheduler", decode_stagger: int
    ) -> "PPDecodeBalancer | None":
        """None when disabled or without PP decode microbatching."""
        if decode_stagger == 1 or not scheduler.scheduler_config.pp_decode_balancing:
            return None
        return cls(scheduler, decode_stagger)

    def decode_cap(self) -> int | None:
        """The most decodes to schedule this step: the even share when more
        decodes are eligible, else None. Prefill chunks do not count."""
        scheduler = self.scheduler
        num_decoding = num_eligible = 0
        for request in scheduler.running:
            if request.is_prefill_chunk:
                continue
            # A request counts until it finishes, as its last steps are in
            # flight in its microbatch.
            num_decoding += 1
            if (
                scheduler.current_step >= request.next_decode_eligible_step
                and not scheduler._needs_no_more_steps(request)
            ):
                num_eligible += 1
        share = cdiv(num_decoding, self.decode_stagger)
        return share if num_eligible > share else None
