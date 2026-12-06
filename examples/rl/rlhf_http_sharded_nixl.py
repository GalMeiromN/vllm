# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded-NIXL weight sync on one node, with no Ray: one trainer process ->
one or more `vllm serve` processes of one worker each.

  * OpenAI-compatible API for inference requests
  * HTTP endpoints for the weight-transfer control plane
  * NIXL for the weight data plane

Layout, with `NIXL_DEPLOYMENTS` inference deployments (default 1):
  Inference — one GPU each from GPU 0, a plain `vllm serve` process this
              script starts
  Training  — the next GPU, a bf16 Hugging Face model in this process; its
              trainer engine starts the trainer server, a child process on
              the same GPU that the inference workers pull from over NIXL

With more than one deployment the trainer drives them as one fleet
(`FleetClient`): each gets the same init info but for its `replica_rank`, and
all of them run `update_weights` side by side.

`NIXL_RETRANSMIT=two_waves` turns inference re-transmit on: the first half of
the deployments pull from the trainer and the second half pull from the
first, worker from worker, over NIXL. Unset, every deployment pulls from the
trainer.

The model's WEIGHTS are never read: the trainer builds the config with a fixed
seed and the servers run `--load-format dummy`, so the sync is what is under
test and nothing is downloaded but the config and tokenizer. The trainer
publishes checkpoint names (`CheckpointNameSource`), as the sharded-RDT
examples do.

What it checks (a smoke test, not a numerical equivalence check):
  - generation CHANGES on every deployment after the first sync;
  - generation is UNCHANGED by a second sync;
  - the deployments generate the SAME text after each sync, so the weights a
    deployment pulled from another one arrived intact.

Run:
    python examples/rl/rlhf_http_sharded_nixl.py
    NIXL_DEPLOYMENTS=2 NIXL_RETRANSMIT=two_waves \\
        python examples/rl/rlhf_http_sharded_nixl.py

The servers run with `VLLM_RELOAD_MODE=direct`; sharded NIXL requires direct
reload. Set `NIXL_MODEL` to a tiny model on small GPUs.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from rdt_vllm_serve import (
    http_generate,
    pause_generation,
    resume_generation,
    shutdown_server,
    wait_for_server,
)
from rdt_weight_source import CheckpointNameSource
from transformers import AutoConfig, AutoModelForCausalLM

from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.sharded_nixl_trainer import (
    ShardedNIXLTrainerInitInfo,
)

MODEL_NAME = os.environ.get("NIXL_MODEL", "Qwen/Qwen1.5-MoE-A2.7B")
VLLM_PORT = int(os.environ.get("NIXL_VLLM_PORT", "8100"))
NUM_DEPLOYMENTS = int(os.environ.get("NIXL_DEPLOYMENTS", "1"))
RETRANSMIT = os.environ.get("NIXL_RETRANSMIT", "")
BUFFER_BYTES = int(os.environ.get("NIXL_BUFFER_BYTES", str(1 << 30)))
NUM_BUFFERS = int(os.environ.get("NIXL_NUM_BUFFERS", "2"))

WORKERS_PER_DEPLOYMENT = 1
VLLM_ENDPOINTS = [f"http://127.0.0.1:{VLLM_PORT + i}" for i in range(NUM_DEPLOYMENTS)]
# Deployment i takes physical GPU i; the trainer takes the next one.
TRAINER_DEVICE = NUM_DEPLOYMENTS

PROMPTS = ["The capital of France is", "The future of AI is"]


class FleetClient:
    """Drives every deployment as one fleet: the trainer's weight sync client
    for more than one vLLM server."""

    def __init__(self, endpoints: list[str]) -> None:
        self._clients = [HTTPVLLMWeightSyncClient(e) for e in endpoints]

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        for rank, client in enumerate(self._clients):
            client.init_weight_transfer_engine(
                {**init_info, "replica_rank": rank, "num_replicas": len(self._clients)}
            )

    def start_weight_update(self) -> None:
        for client in self._clients:
            client.start_weight_update()

    def update_weights(self, update_info: dict) -> None:
        # side by side: under a route a deployment pulls from another one
        # while that one pulls from the trainer
        with ThreadPoolExecutor(len(self._clients)) as pool:
            list(pool.map(lambda c: c.update_weights(update_info), self._clients))

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        for client in self._clients:
            client.finish_weight_update(weight_version)


def start_vllm_server(index: int) -> subprocess.Popen:
    """Start deployment `index`: `vllm serve` as a plain process on GPU
    `index`."""
    vllm_bin = os.path.join(os.path.dirname(sys.executable), "vllm")
    if not os.path.exists(vllm_bin):
        vllm_bin = shutil.which("vllm") or "vllm"
    cmd = [
        vllm_bin,
        "serve",
        MODEL_NAME,
        "--port",
        str(VLLM_PORT + index),
        "--enforce-eager",
        "--load-format",
        "dummy",
        # Leave headroom for the receive arena, which vLLM doesn't reserve.
        "--gpu-memory-utilization",
        "0.7",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "8",
        "--weight-transfer-config",
        json.dumps({"backend": "sharded_nixl"}),
    ]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(index),
        # Exposes the weight-transfer and pause/resume endpoints.
        VLLM_SERVER_DEV_MODE="1",
        # sharded NIXL writes through the load plan, which needs direct reload
        VLLM_RELOAD_MODE="direct",
    )
    print(f"[serve] launching: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, env=env)


def generate() -> list[list[str]]:
    """Greedy completions for each prompt, on each deployment."""
    return [http_generate(e, MODEL_NAME, PROMPTS) for e in VLLM_ENDPOINTS]


def sync(engine, label: str) -> None:
    """One weight sync with generation paused around it."""
    for endpoint in VLLM_ENDPOINTS:
        pause_generation(endpoint)
    t0 = time.perf_counter()
    engine.send_weights()
    print(f"[sync] {label} took {time.perf_counter() - t0:.3f}s", flush=True)
    for endpoint in VLLM_ENDPOINTS:
        resume_generation(endpoint)


def show(label: str, outputs: list[list[str]]) -> None:
    print(f"[generate] {label}, per deployment:")
    for texts in outputs:
        print(f"  {texts!r}")


def main() -> None:
    print(
        f"[init] model {MODEL_NAME}, {NUM_DEPLOYMENTS} deployment(s) from GPU 0, "
        f"trainer on cuda:{TRAINER_DEVICE}, retransmit={RETRANSMIT or 'off'}, "
        f"buffer_bytes={BUFFER_BYTES}, num_buffers={NUM_BUFFERS}",
        flush=True,
    )
    servers = [start_vllm_server(i) for i in range(NUM_DEPLOYMENTS)]
    engine = None
    try:
        for endpoint, server in zip(VLLM_ENDPOINTS, servers):
            wait_for_server(endpoint, server)
        before = generate()
        show("BEFORE sync (vLLM's own dummy init)", before)

        # The trainer server shares this process's device, so set it first.
        torch.accelerator.set_device_index(TRAINER_DEVICE)
        torch.manual_seed(0)
        config = AutoConfig.from_pretrained(MODEL_NAME)
        with torch.device("cuda"):
            model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)

        print("[sync] building the trainer engine...", flush=True)
        engine = WeightTransferTrainerFactory.trainer_init(
            ShardedNIXLTrainerInitInfo(
                rank=0,
                num_consumers=NUM_DEPLOYMENTS * WORKERS_PER_DEPLOYMENT,
                workers_per_replica=WORKERS_PER_DEPLOYMENT,
                buffer_bytes=BUFFER_BYTES,
                num_buffers=NUM_BUFFERS,
                retransmit=RETRANSMIT,
            ),
            client=FleetClient(VLLM_ENDPOINTS),
            source=CheckpointNameSource(model),
        )

        sync(engine, "iter 0")
        after = generate()
        show("AFTER sync (the trainer's weights)", after)

        # Sync again; the same weights again, so generation must not move.
        sync(engine, "iter 1")
        again = generate()

        # Greedy decoding, so every comparison is exact.
        for i in range(NUM_DEPLOYMENTS):
            assert after[i] != before[i], (
                f"generation of deployment {i} did not change across the weight "
                f"sync, so the sync moved nothing: {before[i]!r}"
            )
            assert again[i] == after[i], (
                f"a second sync changed generation of deployment {i}: "
                f"{after[i]!r} then {again[i]!r}"
            )
        for texts in (after, again):
            assert all(t == texts[0] for t in texts), (
                f"the deployments disagree after a sync: {texts!r}"
            )
        print(
            f"[ok] retransmit={RETRANSMIT or 'off'}: weights moved on sync 0, were "
            f"stable on sync 1, and the {NUM_DEPLOYMENTS} deployment(s) agree"
        )
    finally:
        if engine is not None:
            engine.shutdown()
        for server in servers:
            shutdown_server(server)


if __name__ == "__main__":
    main()
