"""Checks for bounded short-prefill bypass and decode-first ordering."""

import os
import time
from unittest.mock import patch

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import DeviceConfig, SchedulerConfig, VllmConfig
from vllm.v1.request import RequestStatus


MODEL = os.environ.get("VLLM_TEST_MODEL", "Qwen/Qwen3-0.6B")


def make_scheduler(tmp_path):
    original = SchedulerConfig

    def scheduler_config(*args, **kwargs):
        kwargs.update(bounded_short_prefill_threshold=256,
                      bounded_short_prefill_max_bypass_ms=1000.0)
        return original(*args, **kwargs)

    def cpu_config(*args, **kwargs):
        kwargs["device_config"] = DeviceConfig(device="cpu")
        return VllmConfig(*args, **kwargs)

    with patch("tests.v1.core.utils.SchedulerConfig", scheduler_config), \
            patch("tests.v1.core.utils.VllmConfig", cpu_config):
        return create_scheduler(model=MODEL, max_num_batched_tokens=512,
                                max_model_len=2048, max_num_seqs=16)


def request(tokens, name):
    item = create_requests(1, num_tokens=tokens)[0]
    item.request_id = name
    return item


def test_short_waiter_bypasses_young_long_and_gets_tokens(tmp_path):
    scheduler = make_scheduler(tmp_path)
    running_long = request(700, "running_long")
    running_long.num_computed_tokens = 128
    running_long.status = RequestStatus.RUNNING
    scheduler.running.append(running_long)
    scheduler.requests[running_long.request_id] = running_long
    scheduler.add_request(request(700, "waiting_long"))
    scheduler.add_request(request(256, "waiting_short"))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["waiting_short"] == 256
    assert output.num_scheduled_tokens["running_long"] <= 256
    assert scheduler.waiting.peek_request().request_id == "waiting_long"


def test_old_long_keeps_fcfs_place(tmp_path):
    scheduler = make_scheduler(tmp_path)
    old_long = request(700, "old_long")
    old_long.arrival_time = time.time() - 2
    scheduler.add_request(old_long)
    scheduler.add_request(request(256, "waiting_short"))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"old_long": 512}
    assert scheduler.waiting.peek_request().request_id == "waiting_short"


def test_decode_runs_before_older_long_prefill(tmp_path):
    scheduler = make_scheduler(tmp_path)
    long = request(700, "long")
    long.num_computed_tokens = 128
    long.status = RequestStatus.RUNNING
    decode = request(256, "decode")
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.append_output_token_ids(1)
    decode.status = RequestStatus.RUNNING
    scheduler.running.extend((long, decode))
    scheduler.requests[long.request_id] = long
    scheduler.requests[decode.request_id] = decode
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["decode"] == 1
    assert output.num_scheduled_tokens["long"] == 511
