# Mistral 5 Flash on two DGX Sparks

Serve one [compact Unbound Flash checkpoint](https://huggingface.co/Mixtral104/Mistral-5-Flash-422B-A24B-Unbound-MXFP4-MXFP8-1xB300) on two GB10 GPUs with Hyperflare 0.8.0. Orbit starts one rank per host over ConnectX-7 RoCEv2. Run the controller on the first Spark. The API listens on that host at `http://127.0.0.1:8888/v1`. Use an SSH tunnel for remote clients.

**Experimental.** This is a pruned MXFP4/MXFP8 merge, not native full-width Unbound. Its publisher reports some loss of the edits in layers 12, 14 and 16. The name does not guarantee any particular refusal behavior. Keep the API private. Review the [Unbound license](https://huggingface.co/Mixtral104/Mistral-5-Flash-422B-A24B-Unbound-MXFP4-MXFP8-1xB300/blob/main/LICENSE.md) and the [control model terms](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) before use. This checkout contains no weights or signed cores.

## Preview without downloading

```bash
scripts/check-offline.sh
./start.sh --dry-run
FLARE_PROFILE=control ./start.sh --dry-run
```

`unbound` is the default. `control` selects the [unmodified TTGAI parent](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300). Each profile pins 49 shards, the index, `params.json` and the Tekken tokenizer. The launcher verifies sizes and SHA-256 hashes before export. It gives Ignition a separate Hub view containing only the verified files. Never run scripts from a checkpoint repository.

## Prepare both machines

1. Use the same checkout on both Sparks. Check `free -h`, `df -h` and `rdma link`. Each checkpoint takes about 196 GiB on rank zero. Allow another 184 GiB for the baseline core, plus staging, compiler caches and the worker's payload. Other profiles need their own space. GB10 shares memory with Linux. The launcher checks for 106 GiB `MemAvailable` with vision and MTP together, or 104 GiB otherwise. The Ignition planner can require more during export. Neither check proves that compilation will fit. Do not count swap as available GPU memory.
2. From the checkout root on each host, install the verified ARM64 release, then build the pinned exporter. These steps do not pair agents or change service settings.

   ```bash
   ./model/setup.sh --runtime-only
   export PATH="$PWD/work/tools/flare-0.8.0:$PATH"
   flare doctor
   ./model/setup.sh
   exporter=work/tools/exporter-0.8.0-default
   "$exporter/venv/bin/python" -IB model/check_plan.py --engine "$exporter/hyperflare" --recipes "$exporter/recipes"
   ```

   The release and `model/stack.json` pin the same Hyperflare revision. The exporter uses the source of [recipe PR 620](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/620) with a local patch for the Unbound identity, two-rank placement and compressed expert scales. The upstream recipe has not qualified this combination. `python3 scripts/check-patches.py` checks patch application, not GPU compatibility.
   The planner check uses simulated free-memory limits and the real recipe parser. It does not start CUDA or demonstrate that either host has the required memory.
3. Merge the `[preparation]` checkout printed by setup into each agent's `~/.config/flare/config.toml`. The agent needs the checkout containing `.venv/bin/ignition`. Add the printed absolute Flare directory to the front of the agent service's `PATH`, not just the interactive shell's. Preserve the other PATH entries. Install or update the agents following [NVIDIA's 0.8.0 pairing guide](https://github.com/NVIDIA/hyperflare-inference/blob/v0.8.0/QUICKSTART.md#install-and-pair-the-agents). Review the service change before installing. Pair both agents, including the local agent, from rank zero. Verify their fingerprints in person. Pairing grants code execution as the agent user.
4. In the controller's `~/.config/flare/orbit.toml`, preserve the pairing records and add a cluster with the actual paired names. The first name must match `hostname` on the controller.

   ```toml
   [cluster.sparks]
   nodes = ["spark-a", "spark-b"]
   ```

   ```bash
   flare orbit status --cluster sparks
   flare orbit check --cluster sparks
   ```

   Check both hosts' free memory and disk. Verify the selected rails use the intended private connection. Do not start a download if either agent is missing, a rail fails or another service needs the GPU.

## Automatic memory reclaim

To opt in, set `ORBIT_RECLAIM_PEER` in the controller's private `.env` to the second paired hostname. Use a trusted SSH hostname with an existing host key. Both machines need noninteractive permission to write `3` to `/proc/sys/vm/drop_caches` via `sudo -n /usr/bin/tee`. The launcher does not change sudo policy.

Before preparation, after verifying the weights and before starting a new serving group, the launcher checks each Spark's `MemAvailable`. Only a host below its admission floor with no CUDA clients and zero GPU utilization gets one system-wide reclaim of clean file pages and unused kernel caches. This can slow other disk users. If memory is still short, the GPU is busy, or a check fails, launch stops. No timer, swap cycling, process termination or kernel reserve changes are involved. Remove the setting to disable automatic reclaim.
## Export and serve from rank zero

```bash
install -m 600 .env.example .env  # only if .env does not exist
./start.sh --dry-run
./start.sh
```

First start prepares a signed core through `flare orbit prepare` unless a matching core marker or `FLARE_CORE` exists. `scripts/prepare.sh` runs preparation separately. The agents run `ignition export` and `ignition join`. Do not substitute a single-host two-GPU core. Confirm the development publisher identity interactively on first use. A public profile verifies signatures but does not grant execution trust.

The launcher checks the signed checkpoint revision, SM121 RoCE ranks and concurrency, then starts a uniquely named group. Readiness requires health, the expected model, a nonempty chat reply and both ranks. View groups with `flare orbit ls --cluster sparks`. Use `./stop.sh` to stop only the recorded group. Use `./start.sh restart` to replace it. If an agent is unreachable, restore connectivity and retry `./stop.sh` before preparing again. Keep `STATE_DIR` private and unchanged. Do not remove a service record to work around an error.

The default is text only, one request, 8,192 shared KV tokens and no speculation. To change the KV budget without exporting again, use `CONTEXT=131072 PREPARE=0 ./start.sh restart`. This interrupts the managed group. Check for active clients first. The tested context sizes and resource limits are in [BENCHMARKS.md](BENCHMARKS.md).

## Choose a core

`FLARE_PROFILE`, `PARALLEL`, `PREFILL_CHUNK_SIZE`, `VISION`, `MTP_DRAFT_TOKENS`, `COMPILE_FORWARDS` and `PACK_LM_HEAD` select the export. Set them consistently in the environment for both `scripts/prepare.sh` and `./start.sh`. Each combination has its own marker. Keep the signed baseline and use `PREPARE=0` when loading a trial so a missing core cannot start an unexpected export.

- `PREFILL_CHUNK_SIZE` sets tokens per prefill step, not prompt length. Choices are 512, 1024, 2048, 3136 and 4096.
- By default preparation uses one compiler worker per host. `COMPILE_FORWARDS=0` selects experimental direct graph capture. It skips forward compilation, not kernel tuning or CUDA graph capture. `PACK_LM_HEAD=1` uses bit-exact BF12 plus CSR storage for the vocabulary projection. Neither is enabled by default.
- `MTP_DRAFT_TOKENS=5` captures adaptive speculation and ordinary graphs. On that core set `ORBIT_DRAFT_LIMIT=0`, `3` or `5` at startup to compare ceilings without re-exporting. A ceiling does not force a particular width every round.
- `PARALLEL=2 VISION=1` selects two request lanes and one image lane. The maximum image envelope is 3080 tokens. Vision defaults to 4096 tokens per step and also accepts 3136, the smallest legal multiple of 64. The API shares the `CONTEXT` budget across lanes.

To load an **already prepared** vision core with a 128K shared budget, use:

```bash
VISION=1 PARALLEL=2 PREFILL_CHUNK_SIZE=4096 CONTEXT=131072 MTP_DRAFT_TOKENS=0 PREPARE=0 ./start.sh
```

To switch an idle server to an **already prepared** one-lane speculative text core, use:

```bash
VISION=0 PARALLEL=1 PREFILL_CHUNK_SIZE=512 CONTEXT=8192 MTP_DRAFT_TOKENS=5 ORBIT_DRAFT_LIMIT=3 PREPARE=0 ./start.sh restart
```

Use `python3 -IB model/qualify.py vision`, `python3 -IB model/qualify.py parallel` or `python3 -IB model/qualify.py decode` against the appropriate local profile. The probes expect an unauthenticated loopback API on port 8888. Use `python3 -IB model/quality.py` for the matched text and tool prompts. Treat the replies as untrusted data. The probes do not execute model-generated programs or tool calls.

For the five-seed vision comparison, use [the expanded benchmark](BENCHMARKS.md#vision-accuracy-comparison). It tests colors, shapes, counting, relative positions, OCR, synthetic screenshots and photographs. The [color diagnostics](BENCHMARKS.md#color-diagnostics) add intensity sweeps, gradients, scenes, swatches, two photographs of blue objects and a lossless 48-image resolution panel. Sampling overrides require a core that explicitly supports them. The quick `vision` probe remains an exact-answer smoke test.

The regular launcher never changes `vm.min_free_kbytes`. On the test machines, kernel tuning required a temporary operator-approved reserve adjustment during export only. See the qualification notes before planning another export.
