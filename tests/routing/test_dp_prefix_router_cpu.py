"""CPU unit tests for prefix-cache-aware + prompt-work-debt DP routing."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from vllm.v1.engine.core_client import DPLBAsyncMPClient
from vllm.v1.engine.dp_work_router import (PrefixAffinityTracker,
                                         choose_prefix_work_aware_engine,
                                         compute_prefix_block_hashes)


def test_prefix_hash_and_lru_tracker():
    tracker = PrefixAffinityTracker(num_engines=2, block_size=4,
                                    capacity_per_engine=4)
    p1 = [10] * 8 + [20] * 4
    h1 = compute_prefix_block_hashes(p1, block_size=4)
    assert len(h1) == 3
    assert tracker.match_tokens(h1) == [0, 0]

    tracker.record(0, h1)
    # Exact contiguous prefix match of first 2 blocks (8 tokens) on engine 0
    p2 = [10] * 8 + [99] * 4
    h2 = compute_prefix_block_hashes(p2, block_size=4)
    assert tracker.match_tokens(h2) == [8, 0]

    # Eviction check: recording 3 more distinct blocks evicts oldest block from capacity=4
    p3 = [30] * 12
    h3 = compute_prefix_block_hashes(p3, block_size=4)
    tracker.record(0, h3)
    assert tracker.match_tokens(h1) == [0, 0]


def test_prefers_warm_replica_and_discounts_uncached_debt():
    # 2720-token prompt: engine 0 has 2704 matched tokens (0 extra debt),
    # engine 1 is cold (10 extra debt). Even with 1 running on engine 0,
    # engine 0 should win to preserve the prefix cache hit.
    chosen, extra = choose_prefix_work_aware_engine(
        counts=[[0, 1], [0, 0]],
        debts=[0, 0],
        start_index=0,
        prompt_tokens=2720,
        matched_tokens_by_engine=[2704, 0],
    )
    assert chosen == 0
    assert extra == 0


def test_spills_overflow_to_cold_replica_when_warm_replica_is_overloaded():
    # Engine 0 has waiting=4, running=2 (score=18 - 4 affinity = 14).
    # Engine 1 is idle (score=0 + 10 uncached_extra = 10 < 14).
    # Bounded affinity must spill to engine 1 instead of starving requests.
    chosen, extra = choose_prefix_work_aware_engine(
        counts=[[4, 2], [0, 0]],
        debts=[0, 0],
        start_index=0,
        prompt_tokens=2720,
        matched_tokens_by_engine=[2704, 0],
    )
    assert chosen == 1
    assert extra == 10


def test_dplb_client_prefix_routing_dispatch_first_token_and_abort():
    class FakeClient:
        get_core_engine_for_request = DPLBAsyncMPClient.get_core_engine_for_request
        _release_prefill_debt = DPLBAsyncMPClient._release_prefill_debt

        def __init__(self):
            self.client_count = 1
            self.eng_start_index = 0
            self.lb_engines = [[0, 0], [0, 0]]
            self.core_engines = ["engine0", "engine1"]
            self.reqs_in_flight = {}
            self._work_aware_routing = False
            self._prefix_aware_routing = True
            self._prefill_debt_by_engine = [0, 0]
            self._prefill_debt_by_request = {}
            self._prefix_tracker = PrefixAffinityTracker(2, block_size=16)
            self.resources = SimpleNamespace(engine_dead=False)
            self.aborted = []

        async def _abort_requests(self, request_ids, engine):
            self.aborted.append((list(request_ids), engine))

    client = FakeClient()
    shared_prefix = list(range(100, 100 + 2688))
    req1 = SimpleNamespace(request_id="r1", data_parallel_rank=None,
                           prompt_token_ids=shared_prefix + [1] * 32)
    # 1. Cold request 1 routes to engine0 (start_index=0), adds debt=10
    assert client.get_core_engine_for_request(req1) == "engine0"
    assert client._prefill_debt_by_engine == [10, 0]

    # Simulate first token emitted on r1 -> debt released; engine0 now idle/running=1
    out1 = SimpleNamespace(outputs=[SimpleNamespace(request_id="r1", new_token_ids=[42])],
                           finished_requests=None)
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, out1))
    assert client._prefill_debt_by_engine == [0, 0]
    client.lb_engines = [[0, 1], [0, 0]]

    # 2. Request 2 shares the 2688-token prefix: routes to warm engine0 with 0 extra debt!
    req2 = SimpleNamespace(request_id="r2", data_parallel_rank=None,
                           prompt_token_ids=shared_prefix + [2] * 32)
    assert client.get_core_engine_for_request(req2) == "engine0"
    assert client._prefill_debt_by_engine == [0, 0]

    # 3. Unrelated cold long request routes to idle engine1 with debt=10, then abort clears debt
    req3 = SimpleNamespace(request_id="r3", data_parallel_rank=None,
                           prompt_token_ids=[999] * 2720)
    assert client.get_core_engine_for_request(req3) == "engine1"
    assert client._prefill_debt_by_engine == [0, 10]
    asyncio.run(DPLBAsyncMPClient.abort_requests_async(client, ["r3"]))
    assert client._prefill_debt_by_engine == [0, 0]
