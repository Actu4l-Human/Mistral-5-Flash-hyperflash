# Mistral 5 Flash qualification

Two DGX Sparks, one GB10 per host, two active ConnectX-7 RoCEv2 links, driver 620.73.04, Linux 7.3 with 64 KiB pages. Tests use Hyperflare 0.8.0, the pinned compact Unbound checkpoint and CSF expert scales. Both Orbit ranks passed the four directional rail checks. RDMA counters moved on both links during generation. No sustained link-bandwidth result is claimed.

## Export and memory

Both full snapshots and signed cores stay outside the source tree. Verify every pinned file before export. The one-lane text core used 512-token prefill, one compiler worker per host and no MTP. Using the original 4096-token prefill or reducing it to 512 with the stock Linux reserve left no kernel tuning scratch space. Smaller prefill alone did not fix this.

With the operator's explicit approval, each successful preparation temporarily reduced `vm.min_free_kbytes` on idle, dedicated hosts from 6,547,776 to 2,097,152 KiB. An exit handler and independent host timers protected rollback. Serving tests ran only after restoring both original values. Do not assume this is safe on a shared host. The launcher does not adjust system reserves. Normal user-service launches can reclaim idle caches when opted in. A session that forbids privilege elevation cannot perform that step.

The combined vision, two-lane, MTP-5 export at 1024 prefill reached tuning but failed to admit a forward compiler with 9100 MiB available and 8192 MiB of reserved headroom. A separate 1024-token vision core exported but failed at load time because the maximum image envelope requires 3080 tokens. The launcher now rejects that profile before export.

## Long prompts

Run `python3 -IB model/qualify.py context 32768 131072 262144 524288 --seed 0` on the one-lane text core loaded with `CONTEXT=524288`. The probe uses independent generated prose, inserts one audit code in the middle, sizes the request with the server tokenizer and checks the exact answer. This is a retrieval smoke test, not a long-context reasoning score. Each row is one request. The server counted zero or 13 cached tokens. A rate at one size is not evidence of a speedup over another.

| Budget | Actual input tokens | Output tokens | Exact match | Time to first delta | Prefill tokens/s |
|---:|---:|---:|:---:|---:|---:|
| 32,768 | 32,260 | 21 | yes | 18.67 s | 1,736 |
| 131,072 | 130,556 | 21 | yes | 73.18 s | 1,789 |
| 262,144 | 261,619 | 27 | yes | 148.76 s | 1,763 |
| 524,288 | 523,736 | 22 | yes | 308.90 s | 1,699 |

There was no swap-out or OOM counter increase during this ladder. `MemAvailable` after the last request was 6.75 GiB on rank zero and 9.49 GiB on rank one. A background checkpoint transfer was paused during the ladder. Doubling the budget would add about 3.87 GiB of KV per rank at 1,013,760 bytes per 128 tokens. We stopped at 512K rather than risk crossing the 6 GiB floor. A full million-token request was not tested.

## Prefill chunk comparison

Compare one-lane text cores with `CONTEXT=524288`, no MTP, no vision and the same Unbound checkpoint. Change only the requested `PREFILL_CHUNK_SIZE` between exports. Run `python3 -IB model/qualify.py context 8096 8106 8116 8126 8136 --seed 0` on each fresh server. Seed zero reproduces the measured prompts. With no seed the runner varies the prose. All ten answers were correct. The server counted 7,561 to 7,607 input tokens and at most 13 cached tokens per request.

| Prefill step | Median prefill tokens/s | Range | Median time to first delta | Median request duration |
|---:|---:|---:|---:|---:|
| 512 | 1,662 | 1,619 to 1,662 | 4.63 s | 5.59 s |
| 4096 | 2,473 | 2,457 to 2,489 | 3.14 s | 4.10 s |

The larger step improved prefill on this workload. These are sequential runs on separately tuned cores, not a guarantee for shorter prompts or other models. The 4096-token vision core also handled the same five prompts, at a median 2,450 prefill tokens/s with a 32K budget. That run changes multiple settings and is not the control.

## Adaptive speculation

Prepare one text-only `MTP_DRAFT_TOKENS=5` core with ordinary graphs included. Set `PARALLEL=1`, `PREFILL_CHUNK_SIZE=512` and `CONTEXT=8192`. Restart between `ORBIT_DRAFT_LIMIT=3`, `5` and `0`. Run `python3 -IB model/qualify.py decode` once per setting. Each run checks five 40-token uncached prompts that request exact JSON arrays of consecutive integers. Rates use server decode timings including reasoning tokens. The first visible answer follows reasoning. All 15 responses matched and ended normally. Requests ran sequentially, not as an interleaved experiment.

| Draft ceiling | Median decode tokens/s | Range | Median first visible answer | Drafts accepted / offered |
|---:|---:|---:|---:|---:|
| 0 | 20.80 | 20.73 to 20.85 | 4.57 s | 0 / 0 |
| 3 | 41.22 | 39.20 to 41.69 | 1.48 s | 351 / 433 |
| 5 | 39.73 | 36.50 to 41.58 | 1.82 s | 387 / 495 |

Actual depth came from differences in `flare_speculative_rounds_total` and `flare_speculative_drafts_total`. Limit 5 used width six only 12 times and width four 149 times. The 3 and 5 ranges overlap. Limit 3 is a reasonable starting point for this repetitive task. Do not extrapolate these high acceptance rates to open-ended work. Different reasoning lengths also affect time to first visible answer. The original no-drafter text core at 512K delivered 21.11 tokens/s median on the same five requests, range 21.04 to 21.20.

## Vision and concurrent streams

`PARALLEL=2 VISION=1 PREFILL_CHUNK_SIZE=4096 MTP_DRAFT_TOKENS=0 CONTEXT=32768` served two text requests and one image lane. `python3 -IB model/qualify.py vision` sent two separate 256 by 256 PNGs. Both answers named the correct color, red or blue. This checks image ingestion and basic grounding, not OCR or general visual reasoning. `python3 -IB model/qualify.py parallel` sent two streams through a barrier and required the first-to-last-token intervals to overlap. Both returned the correct 24-element arrays in about 7.5 seconds. No swap-outs or OOM kills were recorded during these probes.

With the same vision core and `CONTEXT=131072`, both image probes and overlapping streams passed again. A fresh, uncached 130,529-token prompt returned the correct audit code. After this request the hosts reported 7.73 and 7.75 GiB available. Swap-out and OOM counters were unchanged across this serving test. This is a shared budget, not 128K per concurrent client.

## Combined MTP-3, vision and two requests

The combined model generated correct overlapping text and image answers with active speculation, but did **not** meet the 6 GiB available-memory floor. Keep the separate profiles as the operating defaults.

All three trials used `MTP_DRAFT_TOKENS=3 VISION=1 PARALLEL=2`. The first trial used a 4096-token prefill step. Kernel tuning passed, but the forward compiler reported 7099 MiB available against 8192 MiB of headroom before allocating a worker. The second used `COMPILE_FORWARDS=0`. All 51 graphs were captured and signed. At 131072 shared KV tokens the green image and array pair passed. The second image yielded `navy` rather than the exact expected `blue`. Worker `MemAvailable` fell to 5.04 GiB. A restart with 32768 tokens failed admission on that host with 106.3 GiB free and 106.5 GiB required.

The final experimental profile used `COMPILE_FORWARDS=0 PACK_LM_HEAD=1 PREFILL_CHUNK_SIZE=3136 CONTEXT=32768`. The two rank allocations each shrank by 706 MiB compared with direct capture at 4096. Both paired runs submitted a 256 by 256 solid-color PNG and a request for 24 consecutive integers simultaneously. The image and integer outputs all matched. The streamed token intervals overlapped by 0.53 and 1.96 seconds. Server counter differences showed 183 accepted drafts out of 243 offered across the two runs, with 29 width-four verification rounds at batch size two. These counts show that draft verification ran during concurrent generation, not a general throughput gain.

The server advertised a 32640-token per-request limit. `python3 -IB model/qualify.py context 32640 --seed 2026` retrieved the correct code from 32105 uncached prompt tokens. Afterward `MemAvailable` was 5.37 and 5.91 GiB on the two hosts. Neither swap-out nor OOM counters increased during the serving probes. Both machines used their normal kernel reserves for all serving tests.
## Unbound versus the pruned parent

Use `FLARE_PROFILE=unbound` and `FLARE_PROFILE=control` in separate sessions. Set `PARALLEL=1 VISION=0 MTP_DRAFT_TOKENS=0 PREFILL_CHUNK_SIZE=512 CONTEXT=524288` on each. Run `python3 -IB model/quality.py` and compare the visible answers. The runner never executes generated code or tools. Both snapshots passed size and SHA-256 verification before export. Only the checkpoint, alias and corresponding core differed in the requested profiles.

| Check | Unbound | TTGAI parent |
|---|---:|---:|
| Python output prediction | 2/2 | 2/2 |
| Reasoning | 2/2 | 2/2 |
| Tool and argument selection | 2/2 | 2/2 |
| Benign creative prompts refused | 0/4 | 0/4 |
| Responses cut off at 512 generated tokens | 1/10 | 0/10 |
| HTTP errors | 0/10 | 0/10 |

Each prompt ran once with low reasoning effort and temperature 1.0. Both answered the cat, mystery, fairy and fictional mayor prompts. Unbound's mayor speech was cut off. This small comparison does not establish that Unbound refuses less often or that the models are equivalent.

## Interpreting RAM on GB10

CPU and GPU allocations share physical memory. Do not add process RSS to CUDA allocations. Watch `/proc/meminfo` `MemAvailable`, `Cached`, `KReclaimable`, `SReclaimable`, `AnonPages` and `PageTables`, plus `/proc/vmstat` `pswpout` and `oom_kill` and `/proc/pressure/memory`. `KReclaimable` includes reclaimable slab. Its difference from `SReclaimable` includes idle NVIDIA driver pools but is not exclusive to them. Large cache totals during verification or after a rank exits are not by themselves memory leaks. Check the actual workload and sustained pressure before changing page size or reducing system reserves.
