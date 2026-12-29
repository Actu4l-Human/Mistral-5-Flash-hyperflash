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

## Text and tool workloads

Run `python3 -IB model/text_bench.py --depth 3 --seeds 5` on the unmodified two-lane Unbound core with `CONTEXT=262144`, `PREFILL_CHUNK_SIZE=3136`, `VISION=1`, `MTP_DRAFT_TOKENS=3`, `COMPILE_FORWARDS=0`, `PACK_LM_HEAD=1` and balanced scheduling. The shared context is a capacity, not the measured prompt length. All 35 requests passed with no sampling clamps. Timings include reasoning. The first delta may precede the first visible answer.

Each seed looks up a value in a 256-entry Python table. Both repair requests replay the same history, including the lookup answer. Only the cache salt changes. The order alternates by seed. The warm request reused 3,379 of 3,423 prompt tokens each time. The cold control reused none. Total server prefill was 37,080 tokens, equal to the sum of uncached prompt lengths.

| Repair request | Median first delta (range) | Median first visible answer (range) | Median server prefill (range) |
|---|---:|---:|---:|
| Cold | 1.961 s (1.950–1.975) | 2.312 s (2.192–2.874) | 1.866 s (1.856–1.879) |
| Warm | 0.297 s (0.285–0.304) | 0.617 s (0.546–0.939) | 0.205 s (0.194–0.212) |

A separate one-seed check after 36 short requests reused only 13 tokens on the warm repair. Its first visible answer took 2.360 s. The benchmark flagged the partial hit. Four more fresh histories, alternating the order of warm and cold repairs, each reused 3,379 tokens. The cause of the partial hit is unresolved. A stable salt allows reuse but cannot guarantee that a prefix is still available.

Each seed also pairs a Python output prediction with a function call, once serially and once concurrently. All five concurrent pairs overlapped during generation. Aggregate rate divides all generated tokens by the pair's elapsed time. Output lengths varied even at matched seeds. The concurrent pairs had higher aggregate rates but slower individual first deltas. One concurrent pair took longer to finish than its serial control.

| Submission | Median aggregate tokens/s (range) | Median first delta across 10 requests (range) | Median pair time (range) |
|---|---:|---:|---:|
| Serial | 32.24 (30.26–36.90) | 0.348 s (0.314–0.383) | 4.769 s (4.098–5.210) |
| Concurrent | 44.23 (40.71–46.47) | 0.619 s (0.608–0.708) | 3.609 s (2.604–5.291) |

The server accepted 1,341 of 1,891 drafts across the panel. The tool calls accounted for 378/507 and the short Python predictions for 674/997. These counts measure acceptance, not a comparison with drafting off. The kernel timing counters cover whole speculative programs, not verification alone. No alternate server policy or draft ceiling is included in this comparison.

### Should the coding request go first?

```bash
python3 -IB model/text_bench.py --depth 3 --suite pairs --seeds 6 --stagger-ms 400
```

The client rotated all six orderings of three submission strategies. The server stayed on `balanced`. The delay was chosen from the first panel's serial first-delta times. All 36 requests passed, with 5,121 uncached prompt tokens, 2,689 generated tokens, 1,745 of 2,608 drafts accepted and no clamps. Generation overlapped in all 12 non-serial pairs. Times start at the first submission, including the tool delay. Each cell shows the median and range over six pairs.

| Submission | First code delta (s) | First visible code (s) | Tool complete (s) | Both complete (s) | Aggregate tokens/s |
|---|---:|---:|---:|---:|---:|
| Serial | 0.324 (0.315–0.333) | 2.503 (2.002–3.079) | 4.733 (3.976–5.325) | 4.733 (3.976–5.325) | 31.14 (30.16–33.65) |
| Simultaneous | 0.616 (0.601–0.625) | 2.821 (2.552–3.745) | 2.549 (2.240–2.809) | 3.086 (2.810–4.135) | 42.88 (41.24–43.78) |
| Tool 400 ms later | 0.322 (0.316–0.339) | 3.593 (2.358–4.867) | 2.948 (2.776–3.278) | 3.975 (2.863–5.266) | 40.95 (33.42–44.58) |

For these independent jobs, submit both together. Delaying the tool made the first code delta earlier and the tool completion later in every pair. It did not reliably bring forward visible code. The coding requests generated 538 reasoning tokens with the delay versus 438 without it. Output length varied, and the two concurrent throughput ranges overlap.

### Native draft limits and scheduling

All five settings used the same signed, unmodified MTP-3 core and the two-lane configuration above. The earlier prefix-cache and submission comparisons also used that core. None measures a recipe change. For each setting, use `PREPARE=0`, set `FLARE_SCHEDULER_POLICY` and `ORBIT_DRAFT_LIMIT` at launch, then run `python3 -IB model/text_bench.py --depth N --seeds 5` with the **loaded** depth from `flare_speculative_draft_tokens`. Leave `ORBIT_DRAFT_LIMIT` unset for the original balanced profile. Use an idle maintenance window with the existing reclaim permission on both hosts.

The rows are in run order. The final row is a fresh reference after restoring the original profile. All 175 requests passed with no sampling clamps. Each setting had 53,975 prompt tokens, 16,895 reused and 37,080 computed. The same five seeds produced different output lengths. Rates and times are medians (min–max) across five coding and tool pairs per submission method. Concurrent time ends when both requests finish. Draft counts cover all 35 requests in a row.

| Policy | Cap → loaded depth | Accepted / offered | Serial tokens/s | Concurrent tokens/s | Concurrent time (s) |
|---|---:|---:|---:|---:|---:|
| Balanced | 0 → 0 | 0 / 0 | 19.59 (19.08–19.69) | 26.19 (25.07–30.95) | 6.283 (4.039–7.101) |
| Balanced | 2 → 1 | 935 / 1,061 | 27.59 (26.57–28.08) | 36.26 (35.97–41.90) | 4.726 (3.316–5.635) |
| Interactive | 3 → 3 | 1,280 / 1,828 | 33.14 (28.78–36.94) | 43.79 (40.26–50.60) | 3.379 (2.861–3.924) |
| Throughput | 3 → 3 | 1,335 / 1,941 | 30.88 (29.97–34.64) | 40.86 (38.02–46.38) | 4.074 (2.858–4.485) |
| Balanced | Core → 3 | 1,337 / 1,936 | 32.49 (30.13–34.37) | 40.83 (39.08–47.04) | 3.679 (2.721–4.703) |

Both ranks captured widths 1, 2 and 4 for one and two lanes. Cap 2 removed width 4, leaving only one draft token at most. This is not a two-draft result. With balanced scheduling, depth 3 beat both lower limits in serial rate, concurrent rate and concurrent completion time in all five matched seeds. Interactive had the highest median concurrent rate, but its range overlapped both other policies. It beat balanced on rate in only two of five seeds. Keep balanced MTP-3 for this workload. One launch per setting in a fixed order cannot isolate small policy effects.

During the four trials and recovery, the worker recorded 249 additional swap-out pages and 114 allocation stalls. Neither host recorded an OOM kill. The final reference panel added no swap-outs or allocation stalls. The 4 GiB kernel reserves and the 6 GiB runtime reserve stayed in place.

### Embedding memory estimate

`embed-v1` halves the 262,144 × 5,632 BF16 table, saving 1,408 MiB per rank before communication buffers. With two ranks, vision, MTP-3 and 3,136-token chunks, the pinned RoCE layout calculator adds 68.06 MiB per rank for the larger gather slots. At 4,096 tokens it adds 99 MiB. These are storage calculations, not measured resident savings. Each lookup also needs a gather.

### Isolated GPU kernels

One GB10 replayed CUDA graphs of the pinned and candidate Triton kernels, with synthetic buffers, two warm-ups and ten alternating CUDA-event samples per side. Each sample covered 16 graph replays of 32 gate/pack pairs or four snapshot/rollback pairs. Values below are microseconds per pair. The checks compared the gate, packed scores, history snapshots and rollback outputs for zero through four committed inputs. Timings did not include the selector, the network, the model or client latency.

| Operation | Original median (range) | Candidate median (range) |
|---|---:|---:|
| One row, skip score exchange | 1.534 (1.529–1.537) | 0.830 (0.829–0.865) |
| One row, pack scores | 2.112 (2.110–2.758) | 1.268 (1.261–1.355) |
| 40 convolution layers, one lane, one committed input | 8.71 (8.71–8.75) | 7.69 (7.69–7.72) |
| 40 convolution layers, two lanes, one committed input each | 15.13 (15.09–15.21) | 12.82 (12.81–12.82) |
| 40 convolution layers, two lanes, four committed inputs each | 112.44 (111.25–129.07) | 89.37 (88.77–123.58) |

`short-v1` removes a gate launch. `state-v1` copies one history column instead of three. The four-input rollback ranges overlapped for both batch sizes. The state check also exercises a fresh slot, where the original initial index can point to the null slot rather than the staged tail. There is no evidence this affected normal post-prefill requests. Neither isolated timing proves a serving speedup.

The separate `mx-v1` CUDA check on an idle GB10 matched the unfused packed projection bit-for-bit at 129 × 1,536 and 256 × 5,632. It checked activation and scale bytes, padded scale rows and the A16 bypass with two scratch fill patterns. This establishes numerical parity for those synthetic inputs, not a serving speedup or the precision chosen by a signed export.

### `short-v1` export on two Sparks

Neither export produced a signed `short-v1` core, so there is no serving comparison. Both hosts verified the same pinned exporter. On an idle GB10, `model/check_short_dsa.py --cuda` passed for both TP2 rank indices, including candidate order, mixed lengths, missing MTP slots and padding.

The first attempt passed the 106 GiB load check with 106.06 GiB available on the controller after checkpoint verification. Ignition measured 105.2 GiB usable after headroom and needed 106.7 GiB. With the [108 GiB preparation check](README.md#automatic-memory-reclaim), the second attempt reclaimed idle controller memory after verification, from 106.16 to 110.68 GiB. Both ranks loaded the weights.

Kernel tuning then reported a shared scratch limit of zero bytes. Every `quantization.csf_block_expansion` configuration needs a buffer to track active experts. Ignition takes the smaller of the two ranks' budgets after reserving headroom and pending allocations. The error on rank zero did not identify which host ran short or by how much. The preparation check does not guarantee that tuning will fit.

Both attempts restored the original agent settings and signed balanced MTP-3 service. Neither host recorded an OOM kill. Across the retry and recovery, the controller recorded 494 additional swap-out pages and the worker recorded none. After recovery, all three lookup and repair checks passed with no sampling clamps. The warm repair reused all 103 lookup tokens.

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

## Vision accuracy comparison

Use an idle, unauthenticated loopback server on port 8888. The benchmark needs Pillow 10.1 or later, tested with 12.1.1. No extra package is needed for the launcher or offline checks. Obtain the three sample photographs once. The benchmark checks their SHA-256 digests before sending any images. The [scikit-image source](https://github.com/scikit-image/scikit-image/blob/a160f384523ac70173d069954b7084bee79fb68e/skimage/data/_fetchers.py) credits Stefan van der Walt for Chelsea and Rachel Michetti for the coffee image, both CC0, and SpaceX for the public-domain launch photo.

```bash
photos=work/vision-photos
mkdir -p "$photos"
for image in chelsea.png coffee.png rocket.jpg; do
  curl --fail --location --retry 3 --proto '=https' --proto-redir '=https' \
    "https://raw.githubusercontent.com/scikit-image/scikit-image/a160f384523ac70173d069954b7084bee79fb68e/skimage/data/$image" \
    -o "$photos/$image" || exit 1
done
python3 -IB model/vision_bench.py --photos "$photos" --depth 3 > work/vision-mtp3.jsonl
```

`--depth` checks the loaded server, not a requested override. For each comparison below, start the appropriate already-signed core, then run the same benchmark with `--depth 0` and a new output file. Use `PREPARE=0`, `VISION=1`, `PARALLEL=2` and `CONTEXT=262144` throughout. A restart interrupts service, so check that no other client is using it. Restore the original group afterwards.

| Arm | MTP_DRAFT_TOKENS | ORBIT_DRAFT_LIMIT | COMPILE_FORWARDS | PACK_LM_HEAD | PREFILL_CHUNK_SIZE |
|---|---:|---:|---:|---:|---:|
| Combined | 3 | unset | 0 | 1 | 3136 |
| Same core, off | 3 | 0 | 0 | 1 | 3136 |
| Compiled vision | 0 | unset | 1 | 0 | 4096 |

### Measurements

The three sequential runs used the same Unbound revision, image hashes, case order and seeds 0 through 4. Each ran 30 fresh cases per seed, plus immediate replays of two blue prompts. All 450 fresh prompts had zero cached tokens. All 30 replays hit the prompt cache. All 480 streams finished normally and reported image tokens. Server counter differences showed 4,926 proposed drafts, 2,776 accepted on MTP-3, and none proposed on either disabled run.

| Measurement | Combined | Same core, off | Compiled vision |
|---|---:|---:|---:|
| Exact after trimming, fresh | 133/150 | 138/150 | 138/150 |
| Case or trailing period only, fresh | 6 | 4 | 4 |
| Incorrect content, fresh | 11 | 8 | 8 |
| Original 256 px open-ended blue, correct | 2/5 | 3/5 | 4/5 |
| Original blue with red/green/blue choices, correct | 5/5 | 5/5 | 5/5 |
| Non-color content correct | 95/95 | 95/95 | 95/95 |
| Replays with changed visible answer | 2/10 | 3/10 | 2/10 |

Only solid blue produced incorrect content among fresh requests. The non-color cases cover three shapes, three counts, four spatial relations, three transcriptions, three table cells and three photo questions per seed. Photographs use constrained labels. The five seeds repeat images and are not independent scene samples. These probes do not establish general vision accuracy.

Turning off speculation corrected ten fresh misses but introduced seven new ones. Neither disabling MTP nor using the compiled core eliminated the issue. The compiled comparison also changes head storage, graph capture and prefill step, so it cannot isolate compilation. Constrained wording helped on these images. No model or server fix is inferred.

The JSONL output keeps visible answers and separate `exact`, `format`, `wrong`, `incomplete` and `no-image` grades. Fresh scores exclude replays. Wrong answers count toward accuracy, not process failure. Missing input files, mismatched hashes, request errors, truncations, missing image usage, unexpected cache state or inconsistent speculation counters fail the run. Compare the final `event=end` summary only for completed runs.
## Color diagnostics

Use the same Pillow environment as the vision suite. `--suite colors` runs 38 fresh cases and two replays per seed. It retains the original solid colors and adds red, green and blue at intensities 64, 128, 192 and 255, the two ends of three gradients, three swatch orders, three multicolor houses and three color questions on two photographs. The natural probes ask about wings, petals and grass, with red, green or blue as choices. They do not measure open-ended naming. Obtain the original, unmodified photos separately:

```bash
photos=work/color-photos
mkdir -p "$photos"
curl -fsSL --proto '=https' --proto-redir '=https' https://upload.wikimedia.org/wikipedia/commons/6/65/Blue_morpho_butterfly.jpg -o "$photos/morpho.jpg"
curl -fsSL --proto '=https' --proto-redir '=https' https://upload.wikimedia.org/wikipedia/commons/0/0f/Centaurea_cyanus_3.jpg -o "$photos/cornflower.jpg"
python3 -IB model/vision_bench.py --suite colors --photos "$photos" --depth 3 > work/colors.jsonl
```

- [Blue morpho butterfly](https://commons.wikimedia.org/wiki/File:Blue_morpho_butterfly.jpg), Gregory Phillips, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- [Centaurea cyanus 3](https://commons.wikimedia.org/wiki/File:Centaurea_cyanus_3.jpg), Thayne Tuason, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

### Lossless palette

Generate the 12 RGB swatches at four resolutions. The loader rejects alpha, embedded metadata, mismatched pixels and wrong dimensions. Each picture gets the same open-ended prompt. Raw one-word shade labels are strict targets, not perceptual ground truth. Inspect visible answers separately, especially `navy`, `royalblue` and `skyblue`.

```bash
python3 -B - <<'PY'
from pathlib import Path
from PIL import Image
from model.vision_bench import PALETTE, SIZES
out = Path('work/vision-color-test')
out.mkdir(parents=True, exist_ok=True)
for size in SIZES:
    for name, rgb in PALETTE.items():
        Image.new('RGB', (size, size), rgb).save(out / f'{name}-{size}.png')
PY
python3 -IB model/vision_bench.py --suite palette --photos work/vision-color-test --depth 3 --seeds 3 > work/palette.jsonl
```

### Matched sampling experiment

The regular signed core fixes temperature at 1.0 and top-k at -1. The benchmark validates `flare.sampling_ranges` before sending requests and checks the change in `flare_sampling_parameter_clamped_total` afterwards. On an unsupported core the test fails rather than measuring a silently clamped setting. Use a dedicated, otherwise idle server.

Both experimental cores used the pinned 0.8.0 binaries, two ranks, 262144 shared KV tokens, 4096-token prefill, two lanes, one image lane, compiled forwards, no MTP, no extra head packing and CSF scales. The control uses the unmodified TTGAI pruned checkpoint, not full-width Mistral. The candidate uses the pinned Unbound merge. To reproduce the experiment, prepare separate signed development cores using identical isolated recipe copies on both agents. In `hyperflare_recipes/recipes/mistral5/recipe.py`, import `SamplingRange` from `ignition.declaration` and add `ranges={'temperature': SamplingRange(0.1, 1.0), 'top_k': SamplingRange(-1, 1)}` to `RECIPE.sampling_defaults`. This is an experimental declaration, not a model-author recommendation. Keep the raw checkpoints and regular launcher markers untouched. Verify the new cores' revision, vision settings and live ranges before running.

```bash
# Use a different prefix for each already-loaded, adjustable core.
prefix=work/control
python3 -IB model/vision_bench.py --suite colors --photos "$photos" --depth 0 > "$prefix-default.jsonl"
python3 -IB model/vision_bench.py --suite colors --photos "$photos" --depth 0 --temperature 0.2 > "$prefix-cool.jsonl"
python3 -IB model/vision_bench.py --suite colors --photos "$photos" --depth 0 --greedy > "$prefix-greedy.jsonl"
```

`--greedy` uses `top_k=1` with temperature 1.0. Hyperflare requires positive temperatures. A unique maximum wins, but tied scores may still be sampled. The request order, input pixels and seeds are paired. A fresh random cache salt separates requests except for the two deliberate replays. Use `--case intensity/red-64 --max-tokens 1024` to diagnose truncation separately. Do not replace the main score with the retry. Incomplete streams count as failures and produce a nonzero exit even when a final summary exists.

### Paired color results

Both compiled vision exports used five seeds per case, low reasoning effort, a 384-token total completion limit, temperature 1 unless noted and fixed min-p 0.005. Ranges were confirmed in `/v1/models`, with no observed sampling clamps and no speculative drafts. Each score includes correct content with a different case or trailing period. Truncations count as misses. Ten warm replays per row are excluded. The runs were sequential and each model was exported separately, so small differences do not establish a checkpoint advantage.

| Checkpoint | Decoding | Correct / 190 | Exact | Format only | Wrong | Truncated |
|---|---|---:|---:|---:|---:|---:|
| Deployed Unbound MTP-3 | Default | 178 | 165 | 13 | 11 | 1 |
| TTGAI | Default | 183 | 178 | 5 | 5 | 2 |
| TTGAI | Temperature 0.2 | 187 | 182 | 5 | 0 | 3 |
| TTGAI | Top-k 1 | 187 | 182 | 5 | 0 | 3 |
| Unbound | Default | 182 | 172 | 10 | 8 | 0 |
| Unbound | Temperature 0.2 | 186 | 180 | 6 | 3 | 1 |
| Unbound | Top-k 1 | 190 | 181 | 9 | 0 | 0 |

All seven runs got the 75 gradient, swatch, house and natural-photo questions correct. The deployed profile is a reference only. Its 3136 step, MTP, direct capture and packed head differ from the six compiled runs. On the separate original 30-case vision suite at default sampling, TTGAI scored 147/150 and compiled Unbound 144/150. Both returned wrong names for at least one open-ended pure-blue image. Every main color-suite truncation was the darkest red field, RGB (64, 0, 0). In separate five-seed trials with 1024 tokens all responses completed, yet the red answer was correct only 4/5, 1/5 and 4/5 for TTGAI and 2/5, 2/5 and 4/5 for compiled Unbound in the same decoding order. The deployed model scored 1/5 on that follow-up. More tokens did not reliably fix this input.

### Resolution and numerical controls

The 48-image open-ended palette used seeds 0, 1 and 2 with cold prompts. The 224, 256, 448 and 512 pixel sides become 224, 280, 448 and 532 respectively, giving 64, 100, 256 and 361 image tokens. Literal-label results penalize valid broader names like `blue` for `royalblue`. Repetition measures agreement, not correctness.

| Checkpoint | Decoding | Exact name / 144 | Same answer on all seeds / 48 | Pure blue correct / 12 | Gray called blue / 12 |
|---|---|---:|---:|---:|---:|
| Deployed Unbound MTP-3 | Default | 67 | 19 | 8 | 7 |
| TTGAI | Default | 72 | 22 | 8 | 7 |
| TTGAI | Top-k 1 | 82 | 39 | 12 | 6 |
| Unbound | Default | 73 | 20 | 9 | 7 |
| Unbound | Top-k 1 | 82 | 41 | 12 | 10 |

The pinned recipe includes [PR 546](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/546) for persistent allocation metadata, and [PR 553](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/553) for TP vision. The former does not change pixel normalization. The latter reports limited combined-stack testing, not isolated cross-node qualification. All 276 indexed vision encoder, pre-projector norm, patch merger and adapter tensors in both source checkpoints were BF16. Comparing hashes for every tensor found zero mismatches over 3,394,281,472 bytes per checkpoint. This does not establish identical exported activations or identical text decoding.

A local CPU check compiled the pinned [image processor](https://github.com/NVIDIA/hyperflare-inference/blob/73a95ac8c240535f869a648079dcdf17b6620189/helios/src/frontend/images/max_side_patch_merge.rs) and compared its input decoding, geometry, positions and normalized patch values with an independent Pillow and NumPy reference. All 22,042,944 FP32 values for the uniform fields matched bitwise. An aligned non-square pattern also matched. Swapping channels, transposing pixels or reading raster-order patches failed the negative controls. The implementation rounds interpolated pixels to bytes, unlike the float resize described by [mistral-common](https://github.com/mistralai/mistral-common/blob/v1.13.1/src/mistral_common/tokens/tokenizers/image.py#L163-L214) and [llmx](https://github.com/mxxm-t/llmx/blob/b5d7b49bea7b706a441300bb48c20ac1d4ef7158/docs/VISION.md#14-mistral-5-pixtral). That distinction can affect edges, but not the verified constant fields. These tests do not compare GPU embeddings, TP2 reductions or an independent full-model execution.

### Ordered short decode and neutral colors

The original main-model-only version of the [ordered exporter](README.md#experimental-short-context-ordering) was tested on one GB10 with two- and four-way merge layouts, including in-place and separate outputs, padding, masked subsets, strides, and a mixed batch crossing the 2,048-position threshold. This was not a four-host test.

The `ordered-v2` exporter also orders context-parallel MTP draft decode. In the Triton 3.8.0 CPU interpreter, isolated draft gate and merge calls sorted the selected positions in decode mode and left prefill unchanged on every logical rank of both layouts. An offline SM121 build of the gated TP2 merge produced the same PTX instructions as the earlier GB10 build. The binaries differed because they include source paths. Reassembling the v2 LLVM input with only the earlier directory name restored the earlier binary hash. These checks do not exercise an exported MTP graph, a collective or a live speculative round.

The two-Spark experiment used a signed, fixed-order MoE, **no-MTP** Unbound core, not the deployed MTP-3 core. A diagnostic runtime loaded the ordered Triton kernel into the 12 single-row decode merge nodes per rank after validating the signed graph. The GPU did the ordering. Recording tensors still required host transfers and synchronization. No new ordered core was exported, and the ordering option alone does not make MoE accumulation deterministic.

All 83 recorded requests had 100 image tokens, zero cached tokens and no sampling clamps. Of 120,912 active position lists, 53,115 changed order. Every list reached attention in ascending order with the same selected positions and padding. Sixteen requests repeated four earlier CPU-ordered trajectories: gray at two seeds, blue at seed 0 and white at seed 0. All matched the sampled IDs, common downstream tensor hashes and complete response hashes. The remaining requests had no CPU reference.

A separate **untraced first request** answered `gray` in 38 tokens. The five traced seed-0 repeats answered `blue` in 122 tokens each. Both ranks confirmed the ordered kernel installation before the first request. Enabling recording added host synchronization after graph launches, not the kernel replacement. There is no first-request trace to separate startup effects from observer effects. These results do not establish repeatability without instrumentation, with speculative decoding or under load.

Use 256 × 256 RGB PNGs, fresh cache salts, seeds 0 and 1, low reasoning effort, temperature 1, top-k −1 and a 384-token limit. With `Name the solid color in one lowercase English word.`, the uniform neutral fields gave these visible answers:

| Equal R, G and B values | Seed 0 | Seed 1 |
|---|---|---|
| 112, 120 | blue | blue |
| 128 | blue | gray |
| 136 | gray | gray |
| 144 | gray | white |

For all uniform images, every captured FP32 channel value matched the expected normalized input on both GPUs. Changing RGB gray to a grayscale PNG or providing an already aligned 280 × 280 gray image left the image embeddings and complete responses unchanged at each seed. At the final answer step for gray 128, the seed-0 history left only `cyan` and `blue` after filtering. The seed-1 history left only `gray`. These distributions are conditional on different generated histories, not classification probabilities for the original image.

For a matched surround test, ask `Name the color at the center of the image in one lowercase English word.` Compare a uniform field with a square of that same color covering pixels 26 through 229 inclusive on both axes, on either black or white. Both seeds called the uniform gray field `blue` and the framed gray squares `gray`. The blue controls changed from `navy` to `blue`. All 36 central tiles had bit-identical input pixels across the surround change, but all 36 projected embeddings changed. This demonstrates sensitivity to visual context, not a specific encoder defect. One separate textured-gray request hit the token limit and is not a color answer.

### Why some grays resemble blue

An offline comparison checked the uploaded pixels and the visual features entering the language model on both ranks of all 83 recorded requests. All **23 distinct uniform RGB fields** were closest by cosine similarity to their own independent FP32 reference. The lowest matching cosine was 0.99984. Each field produced one vector repeated 100 times, not 100 independent samples. Swapping the gray and blue feature matrices as a negative control swapped their nearest matches.

The reference used the verified BF16 checkpoint weights promoted to FP32. For a uniform field, every attention value vector is identical, so any softmax-weighted average gives that same vector in exact arithmetic. Computing one row per color agreed with full attention to within 0.014% relative L2 across 35 stages for black, white, gray, red, green and blue. Framed and textured images always used full attention.

Equal RGB channels do not stay equal after the image processor subtracts a different mean from each channel and divides by its standard deviation. For gray 112, the resulting three-component direction had cosine 0.9531 with normalized pure blue. After patch projection, the gray vector had only 5.75% of the blue vector's norm. The first RMS normalization brought that ratio to 96.93%. A control 1/16 of the way from the normalization mean toward pure blue, rounded to RGB (115, 109, 114), gave a final FP32 cosine of 0.99991 with pure blue.

Across all 256 neutral levels the reduced FP32 reference was closest to pure blue at gray 114, by both cosine and Euclidean distance. Full attention confirmed the local peak. For comparison, the highest cosine between any gray and pure red, green, cyan, magenta or yellow was 0.95506. The table compares final projected features with pure blue **within each implementation**. A dash means there was no captured GPU example.

| Equal R, G and B | Full CPU FP32 cosine | Recorded TP2 cosine |
|---|---:|---:|
| 112 | 0.99366 | 0.99397 |
| 113 | 0.99471 | — |
| 114 | 0.99527 | — |
| 115 | 0.99477 | — |
| 120 | 0.97211 | 0.97209 |
| 128 | 0.91816 | 0.91794 |

This similarity exists without GPU arithmetic or sampling, but it does not predict the label. Gray 96 was closer to blue than gray 120 in FP32, yet the two seeds gave `white` and `navy` for 96 and `blue` twice for 120. The uniform tests rule out a simple substitution of blue features for gray in these captures. They cannot check attention weights or positional encoding because the value vectors are identical.

### Surround and precision controls

For all four framed squares, the same 36 central tiles matched the corresponding solid field exactly through patch projection and the first RMS normalization. They differed after the first transformer block even in the independent FP32 calculation. The encoder can therefore respond to the surround without any change to those central pixels or any low-precision computation.

The following comparisons hold the captured 280 × 280 normalized input fixed. Each entry is the L2 norm of the difference across all 100 projected rows, divided by the norm of the independent FP32 output. The raster-order reference uses the recipe's eager attention. The pixels-only column rounds the normalized input to BF16 once and returns to FP32 before projection. The BF16 column also uses BF16 intermediate activations, with attention scores and softmax in FP32.

| Input | Raster FP32 | Pixels only | Eager BF16 | Recorded TP2 |
|---|---:|---:|---:|---:|
| Gray 128 | 0.003% | 0.049% | 0.83% | 1.02% |
| Gray on black | 0.010% | 0.536% | 17.72% | 20.34% |
| Gray on white | 0.007% | 1.944% | 18.50% | 26.90% |
| Blue | 0.003% | 0.011% | 0.78% | 0.82% |
| Blue on black | 0.017% | 0.508% | 23.37% | 30.42% |
| Blue on white | 0.009% | 1.232% | 32.17% | 32.86% |

For the frames, the eager BF16 difference first exceeded 5% in transformer blocks 20–23 (counting from one). The pixel cast alone never reached 5%. The eager BF16 and TP2 differences from FP32 pointed in different directions, with whole-image cosines of 0.032–0.468 between the difference vectors. Even on the 36 unchanged central tiles of blue on white, where the two relative differences were almost equal (57.5% and 57.8%), their cosine was only 0.529.

The two paths use different kernels and reduction orders. These results show numerical sensitivity, not which operation caused a particular answer or that changing precision would improve accuracy.

## Interpreting RAM on GB10

CPU and GPU allocations share physical memory. Do not add process RSS to CUDA allocations. Watch `/proc/meminfo` `MemAvailable`, `Cached`, `KReclaimable`, `SReclaimable`, `AnonPages` and `PageTables`, plus `/proc/vmstat` `pswpout` and `oom_kill` and `/proc/pressure/memory`. `KReclaimable` includes reclaimable slab. Its difference from `SReclaimable` includes idle NVIDIA driver pools but is not exclusive to them. Large cache totals during verification or after a rank exits are not by themselves memory leaks. Check the actual workload and sustained pressure before changing page size or reducing system reserves.
