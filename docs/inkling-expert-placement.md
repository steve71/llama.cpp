# Per-expert placement across two GPUs (Inkling 2 Mini on RX 9070 + RX 6600)

End goal: this fork (github.com/steve71/llama.cpp) is the fastest and most accurate engine on this desktop for both
Inkling 2 Mini and Qwen4, replacing Avalon. Qwen4 bar to beat: Avalon rdna4 ~141-148 t/s decode (IQ4K + MTP drafting),
GSM8K 197-199/200. Inkling bar: llama.cpp dual ~50-58 t/s, KL vs Strata ~0.001 on answers.

## Qwen4 track (after the Inkling cache work, shares it; single GPU unless the 6600 gives a measured gain)
1. Baseline on this fork: llama.cpp + Qwen4 Q4_K_XL with --moe-cache-mib, then with --spec-type draft-mtp (does the GGUF
   carry the MTP layer?). Measure decode, prompt, GSM8K.
2. Find each part of the gap to Avalon with llama-bench + GGML_CUDA_DISABLE_FUSION: cache policy, MTP, Avalon's own
   fused Qwen4 kernels, friendsfan's RDNA4 kernels (hc-mix, qwen4-hc, GDN WMMA: they target Avalon's code, re-port to
   upstream's qwen4exp kernels), Avalon's IQ4K quant.
3. Port the parts that matter, largest first; GSM8K + KL after each.

Branch `inkling-expert-placement` (local only). Goal: faster than the per-layer dual split (~50 t/s at 160K,
~58 at 8K) with identical outputs; checked every step by speed and by teacher-forced KL / top-1 vs Strata
(`~/ai/benchmarks/inkling-kld`).

## Facts this builds on (measured 2026-12-15/16)
- Experts: layers 0-19 NVFP4 0.534 GiB each, 20-23 Q8_0 1.009 GiB each (14.7 GiB); other weights 1.7 GiB.
- Layers 6-17 run three times per token (logical layers 24-47 alias them: `post_arch_tensors`).
- PCIe: 9070 x16 ~28 GB/s; 6600 x1 1.65 GB/s, ~100 us round trip for small transfers.
- Upstream MoE cache (`src/llama-moe-cache.cpp`): per-group slot banks, per-layer slot maps, SLRU with
  recency/frequency decay; misses either uploaded or computed "on the host" (`build(..., cpu_ids, cached=false)`
  runs where the expert weights live) and summed with the cached part.

## Design
- 9070: all experts of layers 0-17 (fixed); a cache of hot experts of layers 18-23 (dynamic).
- 6600: all experts of layers 18-23; computes the misses (the cache's "host" part runs where the weights are).
- Uploads into the 9070 cache come from the mmap'd model file / direct I/O, never over the x1 link.
- CPU computes no experts.

## Phases
0. Upstream cache as-is (experts in RAM, --moe-cache-mib): hit rate, speed, KL.  [queued]
1. Per-layer hit/miss statistics; routing trace for offline simulation of policies.
2. Model- and cost-aware policy:
   - alias the loop passes onto one slot map (one copy per expert; demand counts 3x naturally);
   - slots per group by marginal hits per byte (Q8_0 misses cost 2x NVFP4);
   - pin structurally hot experts.
3. Second-GPU holder: accept layers whose experts are on another GPU (`llama_moe_cache_is_host_weight`),
   keep a host view of their file range for uploads.
4. Prefetch: predict layer L+1's experts from layer L's hidden state (its router applied early) and start
   their uploads while layer L computes.

## Results
(filled in as measured)

## Changes (uncommitted, built after the evals)
- RDNA4 MMVQ (friendsfan 826886b6a, 9777a5e57) in ggml-cuda/mmvq.cu. Speed check queued (chain3.sh).
- Loop-pass sharing in src/llama-moe-cache.cpp: layers whose expert tensors are those of an earlier layer (inkling2_loop
  logical 24-47) share its LRU keys and slots (layer.phys), keep their own slot map tensor (the scheduler copies a host
  input once per backend and graph, so a shared tensor would skip the later lookups) and their own CPU map.
  Budget and max slots now count each physical layer once. LLAMA_MOE_CACHE_ALIAS=0 restores per-pass entries.

## Notes from reading the upstream cache
- No admission gate: every miss not sent to the CPU is cached (Avalon admits after 3 uses, LFU-gated). Candidate.
- Groups with per-expert scales (Inkling NVFP4) cannot look up on the device: host lookup with a sync per cached layer.
- Phase 3 idea: the CPU share becomes the admission decision: misses below an admission threshold are computed where
  the experts live (6600), the rest are cached on the 9070. Needs a host source for uploads (file mapping / direct I/O
  reader) since the experts are no longer host tensors.
- Admission gate (LLAMA_MOE_CACHE_ADMIT=lfu, LLAMA_MOE_CACHE_ADMIT_MIN): once full, a miss is cached only if its CRF beats
  its victim's (and the minimum); others take zero slots and are computed where the experts live. Needs cpu-share > 0
  (zero slots). Loop passes tick the shared clock only on their first pass.
- Miss holder (LLAMA_MOE_CACHE_HOLDER=1): layers whose experts are all on another GPU are cached too; the misses'
  mul_mat_id runs on that GPU (negative ids skip experts in the CUDA kernels, as on the CPU); uploads read pinned host
  copies made at load (one read over the holder's link), not pinned/direct-I/O mmap.
- Tools: tools/expert-trace/policy_sim.py replays LLAMA_MOE_CACHE_TRACE through scripts/moe-cache-tune.py's ClassLRU
  with alias/gate variants.
- Test queue: ~/ai/benchmarks/evals-20261216/chain3c.sh (results in dev/).
- Prefetch (LLAMA_MOE_CACHE_PREFETCH=1; _P, _MIB, _EVICT): decode only, host-lookup groups only. Learns counts of
  (expert i at lookup A, expert j at the lookup that follows A); at A predicts the next lookup's experts with estimated
  probability >= P and uploads the uncached ones into victims colder than EVICT, at most MIB per lookup, on a second
  instance of the device (own stream) from pinned memory only. Safety: the host lookup synchronizes the compute stream,
  victims exclude this lookup's experts, and the compute stream waits on the prefetch event before it reads or
  overwrites any slot still in flight. Found while designing it: all cache uploads share the compute stream, so the
  "compute the hits while the misses copy" two-pass ordering cannot overlap on the host-lookup path.
  Simulator: policy_sim.py prefetch trace.bin ... (stall GiB/token, prefetch GiB/token, precision).
- Test queue now ~/ai/benchmarks/evals-20261216/chain3d.sh (step 6 = prefetch).

## Results 2026-12-16 (9070 only, all experts in RAM, 9 GiB cache, cpu-share 0.5, 16K ctx, 4 x 400-token texts)
| variant | decode t/s | hit rate (ubatch<=8) | uploaded |
|---|---|---|---|
| upstream (run twice, identical) | 33.5-38.2 (mean ~36) | 86.5% | 193 GB |
| + loop-pass sharing | 43.1-45.6 (mean ~44.7, +24%) | 96.7% | 50 GB |
| + sharing + gate | 43.1-45.9 (same) | 95.1% (more on CPU) | 24 GB |
- Replay simulator predicted 96.4% for sharing (live 96.7%): the simulator is trustworthy.
- KL vs Strata through the cache path (-ub 16): upstream KL 0.0112 / top1 98.07%; sharing+gate 0.0122 / 98.38%.
  Both in the usual band (0.0107-0.0114); the difference comes from which misses the CPU computes (different
  rounding), not from the cache. Next KL check: cpu-share 0 so both run all experts on the GPU.
- RDNA4 MMVQ tweaks: no change (9070+CPU 35.00 -> 35.07, dual 50.07 -> 50.20 tg128): drop them.
- Gate: no speed gain at 9 GiB; halves uploads. Re-check where uploads are the bottleneck (holder, smaller cache).

## Results 2026-12-16, both GPUs (16K ctx, 4 x 400-token texts, decode t/s)
| config | decode | 9070 / 6600 VRAM |
|---|---|---|
| split, layers 17-23 experts on 6600 (production layout) | 50.2-51.3 | 12.4 / 5.9 GiB |
| split, layers 18-23 on 6600 | **53.9-55.1** | 12.9 / 5.4 GiB |
| holder 2 GiB (cache hit 90.7%) | 51.2-52.3 | 14.9 / 5.4 |
| holder 2 GiB + gate (hit 86.2%, uploads 1/3) | 51.7-53.3 | 14.9 / 5.4 |
| holder 3 GiB + gate | 51.6-53.3 | 15.8 / 5.4 |
| holder + gate + prefetch (two settings), holder + prefetch | 51.3-53.2 | |
- Holder does not beat the plain split 18-23 (55). Likely cost: the host lookup synchronizes the 9070 at each held
  layer (per-expert scales rule out the on-device lookup). Next: on-device lookup with per-expert scales.
- KL holder+gate(+prefetch) vs Strata: 0.0117, top1 98.17% (same band). Holder + misses on the 6600 work correctly.
- Prefetch: live it fired rarely (0-14 experts per run; 86-100% of them used); replay precision 30-65%: the pair-count
  predictor is too weak for Inkling. Parked; a router-based predictor would be the next try.
- Free win to check: split 18-23 at 160K (does it fit?) -> production layout +8%.
