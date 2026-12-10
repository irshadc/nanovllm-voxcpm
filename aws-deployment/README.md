# VoxCPM2 on Amazon EC2 G7 and G7e

Tuning and a one-script deployment for serving `openbmb/VoxCPM2` with nanovllm-voxcpm on one
`g7.2xlarge` (G7) or `g7e.2xlarge` (G7e) instance. Every change below was measured on both GPUs.

## What changes

| Step | Change | Where | Default |
|---|---|---|---|
| 1 | Pinned software stack | `deploy.sh` | n/a |
| 2 | Server pool sizing | env vars the deployment service already reads | set by `deploy.sh` |
| 3 | Finer CUDA graph batch buckets | `nanovllm_voxcpm/utils/batch_buckets.py` | off, `NANOVLLM_FINE_BUCKETS=1` turns it on |
| 4 | Compile only the diffusion transformer | `nanovllm_voxcpm/models/voxcpm2/runner.py` | off, `NANOVLLM_COMPILE_DIT=1` turns it on |
| 5 | Warm up before taking traffic | `deploy.sh` | n/a |
| 6 | Streaming audio decoder state in one tensor per layer | `nanovllm_voxcpm/layers/streaming_vae.py` | off, `NANOVLLM_SLOT_VAE=1` turns it on |
| 7 | Decode new requests' prompt contexts in one batch | `nanovllm_voxcpm/layers/streaming_vae.py` | off, `NANOVLLM_BATCH_VAE_CONTEXT=1` turns it on |
| 8 | Cap requests per prefill step | `nanovllm_voxcpm/engine/scheduler.py` | off, `NANOVLLM_MAX_PREFILL_SEQS=8` turns it on |

With none of these variables set, the engine behaves exactly as upstream.

## 1. Software stack

| Item | Version |
|---|---|
| AMI | AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu) |
| NVIDIA driver | 620.70.10 (from the AMI; CUDA 13.2 wheels need a CUDA 13 driver) |
| Python | 3.14 |
| PyTorch | 2.15.0, CUDA 13.2 wheels (Triton 3.9.0, cuDNN 9.26) |
| torchaudio | 2.11.1, the latest release (there is no 2.15); it works with torch 2.11 and later and decodes through torchcodec |
| flash-attn | 2.8.3 prebuilt wheel `cu132torch2.15` from [mjun0812/flash-attention-prebuild-wheels](https://github.com/mjun0812/flash-attention-prebuild-wheels) |
| torchcodec | 0.17.0, CUDA 13.2 build |
| Model | `openbmb/VoxCPM2`, 2.29B parameters, BF16 as published |

The prebuilt flash-attn wheel avoids a multi-hour source build on an 8-vCPU instance. There is no
official flash-attn wheel for torch 2.15, so this one is community-built.
`deploy.sh` pins these with a constraints file, so installing the repo can't upgrade them.

Against the earlier stack (Python 3.12, PyTorch 2.8.0 with CUDA 12.8, Triton 3.4.0, flash-attn 2.8.3.post2),
with the same engine code and settings (steps 2–4 and 6–8), RTF p95 at the same load fell by 10–20% on
the G7e and 5–10% on the G7. The test was 60 s of closed-loop users added every second, with a 300 ms
first-audio p95 limit and an RTF p95 limit of 1.0, 44 reference voices and the production server's texts:

| GPU | Users | RTF p95, old / new | First audio p95, old / new | Peak $ per 1M characters, old / new |
|---|---|---|---|---|
| G7e | 128 | 0.71 / 0.64 | 139 / 119 ms | $0.315 / $0.292 |
| G7e | 160 | 1.01 / 0.80 | 132 / 127 ms | |
| G7 | 64 | 0.85 / 0.79 | 161 / 142 ms | $0.735 (best old run) / $0.659 |
| G7 | 72 | 1.00 / 0.90 | 200 / 143 ms | |

Fixed-seed audio on the new stack is not byte-identical to the old one, as expected with different
kernels. Whisper heard the full probe text for every voice tested. These numbers come from the
production server measured in steps 6–8; `deploy.sh` with this stack has not been run end to end.

| Instance | GPU | GPU memory | On-Demand, us-east-1 |
|---|---|---|---|
| `g7.2xlarge` | 1x NVIDIA RTX PRO 4500 Blackwell | 32 GB | $2.52/h |
| `g7e.2xlarge` | 1x NVIDIA RTX PRO 6000 Blackwell | 96 GB | $3.36/h |

## 2. Server pool parameters

The deployment service defaults (`max_num_seqs=16`, `max_num_batched_tokens=8192`) suit a small GPU
and cap a G7 at 16 requests at once. These values match the engine's own `from_pretrained` defaults.

| Variable | Value | Why |
|---|---|---|
| `NANOVLLM_SERVERPOOL_MAX_NUM_SEQS` | `512` | Compute is the limit, not the batch size. A smaller cap only queues requests. |
| `NANOVLLM_SERVERPOOL_MAX_NUM_BATCHED_TOKENS` | `16384` | Lets many new requests prefill in one step |
| `NANOVLLM_SERVERPOOL_MAX_MODEL_LEN` | `4096` | Fits a 961-character text with room to spare |
| `NANOVLLM_SERVERPOOL_GPU_MEMORY_UTILIZATION` | `0.9` | Leaves room for the compiled kernels. A 25 s clip needs about 11 MB of KV cache. |
| `NANOVLLM_SERVERPOOL_INFERENCE_TIMESTEPS` | `10` (unchanged) | Fewer steps are faster but can lower quality |
| `cfg_value` per request | `2.0` (unchanged) | Guidance stays on to keep quality |

## 3. Finer CUDA graph batch buckets

nanovllm pads each batch up to the next captured CUDA graph size. The default sizes jump
32 → 64 → 96 → 128, so 35 active requests run as a batch of 64. With `NANOVLLM_FINE_BUCKETS=1`,
sizes 12, 20, 24, 28, 40, 48, 56, 72 and so on are added, and the same 35 requests run as 40.

| GPU | Users within limits, before | After | Output |
|---|---|---|---|
| G7 | 55 | 60 (+9%) | identical (fixed-seed mel difference 0.0) |
| G7e | 120 | 150 (+25%) | identical |

Cost: a few more CUDA graphs captured at start.

## 4. Compile the diffusion transformer only

`NANOVLLM_COMPILE_DIT=1` wraps the LocDiT estimator, which runs once per flow-matching step, in
`torch.compile(dynamic=False)`. The rest of the model stays as it is. The dynamo cache limit is
raised to 128, so each batch-size bucket keeps its own graph.

| GPU | Users within limits, after step 3 | After step 4 | Audio seconds per second |
|---|---|---|---|
| G7 | 60 | 80 (+33%) | 64 → 85 |
| G7e | 150 | 170 (+13%) | 151 → 174 |

Quality check: 20 Hindi and Hinglish texts, each rendered eager and compiled with two seeds, then
transcribed with Whisper large-v3. Compile changes the output less than changing the seed does.

| Median | G7 | G7e |
|---|---|---|
| Mel difference, compiled vs eager (same seed) | 7.3 dB | 7.6 dB |
| Mel difference, seed vs seed (normal variation) | 14.9 dB | 15.0 dB |
| Transcript difference, compiled vs eager | 1.4% | 0.8% |
| Transcript difference, seed vs seed | 3.9% | 7.2% |

Compiled and eager clips also sounded the same in a listening test. Costs: engine start goes from
about 70 s to about 4 minutes. Each new batch shape compiles on first use, which step 5 covers.

## 5. Warm up before taking traffic

In the first minute after a start, first audio p95 was 1.3–1.4 s while new shapes compiled.
From the second minute on it was 77–111 ms. `deploy.sh` waits for `/ready`, then runs
`benchmark/bench_closed_loop_users.py` against the service for 60 s at the target user count.
Send production traffic only after that finishes.

## 6–8. Burst starts and the streaming audio decoder

These were measured on a production HTTP server built on this engine, using a reference voice in prompt
continuation mode (each request prefills about 9 s of reference audio). Steps 3 and 4 were already on.
Two things limited it:

- **The streaming audio decoder** kept each request's convolution context separately and joined it with
  a `torch.cat` and a slice per request, per conv layer, on every decode step. The number of small GPU
  ops grew with the batch. `NANOVLLM_SLOT_VAE=1` keeps each layer's context in one `[slots, C, T]`
  tensor and reads and writes it with one gather and one scatter per layer.
- **Burst starts.** When many users start at once, the engine prefilled all of them in one step: 50
  requests took 480 ms, so all 50 waited that long for first audio. After the burst, first audio p95
  inside the server was 60–70 ms. `NANOVLLM_MAX_PREFILL_SEQS=8` prefills at most 8 waiting requests per
  step. `NANOVLLM_BATCH_VAE_CONTEXT=1` sets up the decoder state of the requests in one prefill as one
  batch instead of one at a time, which cut an 8-request prefill from 70–87 ms to 42–62 ms.

| G7e | Before | After step 6 | After steps 6–8 |
|---|---|---|---|
| Decode step, 50 requests | 46.6 ms | 41.1 ms | 41.2 ms |
| Audio seconds per second, 50 users | 112 | 126 | 126 |
| First audio p95, 30 / 40 / 50 users | 412 / 586 / 752 ms | 389 / 530 / 714 ms | 201 / 326 / 452 ms |

| G7 | Before | After steps 6–8 |
|---|---|---|
| First audio p95, 15 / 20 / 25 users | 330 / 444 / 554 ms | 212 / 309 / 335 ms |

(40 s levels, each level starting with every user at once.) With 60 s levels after a 60 s, 40-user
warmup, the G7e passed 40 users (first audio p95 285 ms, RTF p95 0.32, 608 requests a minute, about
$0.475 per 1M characters), and the G7 passed 25 users (288 ms, 0.41, 305 a minute, about $0.71).

Quality: a fixed-seed request decoded alone gave byte-identical audio with steps 6–8 on and off, on both
GPUs. Step 6 is exact. Step 7 only changes the batch size the same convolutions run at, which can change
rounding, as batching already does; `tests/unit/test_streaming_vae.py` checks both against the
per-request path. Step 8 only changes when requests are prefilled.

## Results and price

Method: closed-loop users, each sending its next request as soon as the last one finishes, with
steps 2–5 applied.
- Texts: 20,840 short Hindi, Hinglish and English lines, 194 characters on average.
- Limits: first audio p95 under 300 ms and RTF p95 under 1.
- Max users: 60 s levels, starting at 10 users and adding 5 per level.
- Steady state: 180 s at that user count, minutes 2–3. There were 0 failed requests.
- Path: HTTP streaming 16-bit PCM from the same engine. The repo service encodes MP3, which adds CPU work.

| GPU | Voice | Max users | First audio p95 | RTF p95 | Audio s per s | $/audio minute | $/1M characters |
|---|---|---|---|---|---|---|---|
| G7 | Zero-shot | 35 | 106–111 ms | 0.53 | 68 | $0.00061 | $0.63 |
| G7 | Reference voice | 25 | 95–97 ms | 0.41 | 63–64 | $0.00065–0.00067 | $0.70–0.72 |
| G7e | Zero-shot | 65 | 77–78 ms | 0.52 | 127–131 | $0.00043–0.00044 | $0.45–0.46 |
| G7e | Reference voice | 50 | 78 ms | 0.40 | 129–133 | $0.00042–0.00043 | $0.46–0.48 |

- **Price target:** G7e with a reference voice, about **$0.46–0.48 per 1M characters**.
- **Headroom:** these user counts are conservative. Each level restarted with every user firing at
  once, yet steady first audio stayed at 77–111 ms against the 300 ms limit.
- **Longer texts cost less per character.** With one 426-character English text, in-process, the
  G7e reached 170 users and about $0.31 per 1M characters.

## Deploy

1. Launch a `g7.2xlarge` or `g7e.2xlarge` from the Deep Learning Base OSS Nvidia Driver GPU AMI
   (Ubuntu), with at least 100 GB of disk and outbound internet access.
2. On the instance:

```bash
git clone https://github.com/irshadc/nanovllm-voxcpm.git
sudo ./nanovllm-voxcpm/aws-deployment/deploy.sh
```

You can also pass `deploy.sh` as EC2 user data. It installs everything under `/opt/voxcpm`, runs the
service as the `voxcpm` systemd unit, warms it up and logs to `/opt/voxcpm/logs/`. It is safe to re-run.

| Variable | Default | Meaning |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Use `HOST=0.0.0.0` to serve other hosts, and restrict the port in your security group |
| `WARMUP_USERS` | 35 on G7, 65 on G7e | Concurrent users for the warmup pass |
| `REPO_URL` / `REPO_REF` | this fork / `main` | Source to deploy |
| `MODEL_ID` | `openbmb/VoxCPM2` | Hugging Face model |

Check it:

```bash
curl -s http://127.0.0.1:8000/ready
curl -s -X POST http://127.0.0.1:8000/generate -H 'Content-Type: application/json' \
  -d '{"target_text": "Hello from G7.", "cfg_value": 2.0}' -o hello.mp3
```

The full API is in [deployment/README.md](../deployment/README.md).

## Benchmark it yourself

Use the repo's own benchmark, with the same options:

```bash
VENV=/opt/voxcpm/venv/bin/python
# Through the HTTP service
$VENV benchmark/bench_closed_loop_users.py --url http://127.0.0.1:8000/generate \
  --target-text-file your_texts.txt --num-users 65 --warmup-s 30 --duration-s 180
# Engine only, in-process (stop the service first: sudo systemctl stop voxcpm)
NANOVLLM_FINE_BUCKETS=1 NANOVLLM_COMPILE_DIT=1 $VENV benchmark/bench_closed_loop_users.py \
  --model /opt/voxcpm/models/VoxCPM2 --num-users 65 --warmup-s 30 --duration-s 180
```

Raise `--num-users` until first audio p95 or RTF p95 crosses your limit.
$/1M characters = hourly price ÷ (characters per second × 3600) × 1,000,000.

## Not yet tested

| Change | Expected effect |
|---|---|
| Cache each speaker's prefill KV once per speaker | Recovers part of the reference-voice drop (G7e 65 → 50 users). The prefix cache works in 256-token blocks, and a short reference clip never fills one. |
| Mix new requests' prefill into the decode step | Moves continuous-traffic throughput (about 130 s of audio per second on G7e) toward the burst peak (about 181) |
| Steps 6–8 with the repo's own HTTP service and `deploy.sh` | Measured only on the production server above, so `deploy.sh` leaves them off |
| Keep `TORCHINDUCTOR_CACHE_DIR` across instances | Shorter start and a smaller first-minute spike. `deploy.sh` already keeps it on local disk. |
| `deploy.sh` end to end on the Python 3.14 / PyTorch 2.15 stack | Measured only on the production server (step 1) |
