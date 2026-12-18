"""Unit tests for the time at which the VoxCPM2 engine begins processing a request.

The worker loop reports it once per request (``started`` message, sent before the
first audio chunk) and ``AsyncVoxCPM2Server.generate`` hands it to ``on_started``
without yielding it as audio. No GPU or model needed.
"""

from __future__ import annotations

import asyncio
import queue
import signal
import threading
import time
from types import SimpleNamespace

import numpy as np

from nanovllm_voxcpm.utils.worker_link import WorkerLink


class _FakeImpl:
    """Stands in for VoxCPM2ServerImpl: every request finishes after two steps."""

    def __init__(self, *args, **kwargs):
        self.seqs = []

    def add_request(self, seq_id, *args, **kwargs):
        payload = SimpleNamespace(generated_waveforms=[])
        self.seqs.append(SimpleNamespace(seq_id=seq_id, custom_payload=payload, is_finished=False))

    def step(self):
        output = list(self.seqs)
        for seq in output:
            seq.custom_payload.generated_waveforms.append(np.zeros(4, dtype=np.float32))
            seq.is_finished = len(seq.custom_payload.generated_waveforms) >= 2
        self.seqs = [seq for seq in output if not seq.is_finished]
        return output

    def is_finished(self):
        return not self.seqs


def test_main_loop_reports_start_once_before_first_chunk(monkeypatch):
    import nanovllm_voxcpm.models.voxcpm2.server as mod

    monkeypatch.setattr(mod, "VoxCPM2ServerImpl", _FakeImpl)
    # main_loop ignores SIGINT, which is only allowed on the main thread.
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    queue_in: queue.Queue = queue.Queue()
    queue_out: queue.Queue = queue.Queue()
    worker = threading.Thread(target=mod.main_loop, args=(queue_in, queue_out, (), {}), daemon=True)
    worker.start()

    submitted_at = time.monotonic()
    queue_in.put({"id": "op-1", "type": "add_request", "args": ("seq-1",), "kwargs": {}})
    messages = []
    while not (messages and messages[-1].get("type") == "stream" and messages[-1]["data"] is None):
        messages.append(queue_out.get(timeout=10))
    queue_in.put({"id": "op-2", "type": "stop", "args": (), "kwargs": {}})
    worker.join(timeout=10)

    seq_messages = [m for m in messages if m.get("id") == "seq-1"]
    assert [m["type"] for m in seq_messages] == ["started", "stream", "stream", "stream"]
    assert submitted_at <= seq_messages[0]["data"] <= time.monotonic()


async def _generate_passes_start_to_callback_and_yields_only_audio():
    from nanovllm_voxcpm.models.voxcpm2.server import AsyncVoxCPM2Server

    server = object.__new__(AsyncVoxCPM2Server)
    server.stream_table = {}
    server._link = WorkerLink(asyncio.get_running_loop())

    async def submit(command, *args):
        if command == "add_request":
            stream = server.stream_table[args[0]]
            await stream.put(12.5)
            await stream.put(np.array([1.0], dtype=np.float32))
            await stream.put(None)

    server.submit = submit
    started = []

    chunks = [chunk async for chunk in server.generate("hello", on_started=started.append)]

    assert started == [12.5]
    assert [chunk.tolist() for chunk in chunks] == [[1.0]]
    assert server.stream_table == {}


def test_generate_passes_start_to_callback_and_yields_only_audio():
    asyncio.run(_generate_passes_start_to_callback_and_yields_only_audio())
