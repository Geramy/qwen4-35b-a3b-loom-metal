---
base_model: unsloth/Qwen4-35B-A3B-GGUF
license: apache-2.0
tags:
- loom
- loom-serve
- gguf
- strix-halo
- speculative-decoding
- mtp
- vision
- image-text-to-text
---

# Qwen4-35B-A3B (UD-Q4_K_XL) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`), generated on an AMD Ryzen AI Max+ 395 "Strix Halo" with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.3.0"
loom-fetch huggingface:loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom:vision-mtp --materialize=copy --output=Qwen4-35B-A3B-UD-Q4_K_XL-loom
loom-serve --model=Qwen4-35B-A3B-UD-Q4_K_XL-loom '--device=amdgpu://?completion_spin_ns=4294967295' --preset=vision-mtp
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.

## Send a request

In another terminal (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "loom-fun-Qwen4-35B-A3B-UD-Q4_K_XL-loom", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

AMD Radeon AI PRO R9700 (gfx1201, 32 GB): not a target of this package, not measured: Not yet supported on the R9700 (owner, Dec 3 2026): RDNA4 kernel variants are in progress and not yet validated on R9700 hardware.

## Performance vs llama.cpp

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 51.4 | 103.1 | +91 % | 149.8 | 69 % | 54.0 |
| decode tok/s, 2k context | — | — | — | — | — | — |
| decode tok/s, 32k context | 42.4 | — | — | 137.8 | — | 45.5 |
| prefill tok/s, 1k document | 1010.4 | — | — | 8458.5 | — | 830.2 |
| prefill tok/s, 2k document | 1100.8 | 3326.6 | +202 % | 8329.1 | 40 % | 934.8 |
| prefill tok/s, 8k document | 1125.8 | 3293.5 | +193 % | 8103.8 | 41 % | 976.5 |
| prefill tok/s, 16k document | 1076.1 | — | — | 8089.4 | — | 943.0 |
| prefill tok/s, 32k document | 960.2 | 3306.0 | +244 % | 8060.5 | 41 % | 866.9 |
| 4 streams, aggregate tok/s (drafting off) | 101.3 | — | — | 190.9 | — | 101.0 |
| 4 streams, aggregate tok/s (drafting on) | n/a | 193.8 | — | — | — | — |
| speculative decoding, drafted tokens accepted | — | 69 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1397 (59b716523)`, llama.cpp Vulkan `llamacpp-vulkan/b12973 (59b716523)`; the same GGUF, the same historical baseline and re-measured Loom jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- llama.cpp: 3 sessions, measured 2026-12-03 (llamacpp-rocm b1397 (59b716523)); Loom: re-measured on 2026-12-04, 3 sessions
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): MTP (unsloth/Qwen4-35B-A3B-GGUF / MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second (legacy steady-state window).
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -fa on -c 73728 -np 1 --cache-reuse 0 --jinja --spec-type draft-mtp -md mtp-Qwen4-35B-A3B-Q8_0.gguf (4 streams: -c 16384 -np 4, undrafted)`.
- llama.cpp Vulkan server arguments: `-ngl 99 -fa on -c 73728 -np 1 --cache-reuse 0 --jinja --spec-type draft-mtp -md mtp-Qwen4-35B-A3B-Q8_0.gguf (4 streams: -c 16384 -np 4, undrafted)`.
- Not supported / not measured: llama.cpp ROCm: llama.cpp ROCm b1397 on halo-00 123 W; Loom measured on halo-00 123 W (programs 7701bc39476b).; llama.cpp Vulkan: llama.cpp Vulkan b12973 from bench/baselines_halo00/vulkan_b12973/ (halo-00 123 W)..
- Measured on AMD RYZEN AI MAX+ 395 w/ Radeon 8060S (halo-00, 123 W), AMD Radeon 8060S Graphics (gfx1151), Ubuntu 24.04, a local machine (not an AMD DevLab Dispatch runner), in its 123 W power mode (BIOS performance mode); the DevLab Strix Halo runners run at 85 W. Loom was re-measured at this power; baseline values retain their historical measurement conditions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-12-04; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S (halo-00, 123 W), AMD Radeon 8060S Graphics (gfx1151), Ubuntu 24.04; hrx-loom `0.3.0` (hrx-system `e2c41a7`); source: local run halo-00-qwen4-123w-main3-11a7ec0a.
- llama.cpp Vulkan: measured 2026-12-03; source: local run halo-00-llamacpp-vulkan-b12973.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 228 GB/s and 48 TFLOP/s sustained at 123 W (spec 59), from loom-roofline `roofline.py` (loom-skills `0d4b46e`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 69 %, decode at 32k 61 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

**Environment (Loom measurement)**

- Not recorded for this measurement.

**Sampling (Loom measurement)**

- Not recorded for this measurement.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | ✅ | `reasoning_effort`: low, medium, high, xhigh (default xhigh) |
| speculative decoding | ✅ | MTP, depth 3, on by default; drafter [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-BF16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 1,048,576 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 65,536 (preset `max_tokens`) |

## Correctness

| gate | description | result |
|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ❌ no evidence |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass (gates_full/gates.json PASS) ¹ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass (24/24 PASS on DevLab (CPU-F32 near-tie <= 1.0)) ¹ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass (6/6 PASS (PIL-exact resize, tall 61/61)) ¹ |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ([T,T,T,T] conc=4 == alone; det 0/4) ¹ |
| `spec` | seed-for-seed identical tokens, drafted vs undrafted, at T=1 | ✅ pass (16/16 T=1 identical, 69% acc; 21/21 bitwise) ¹ |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass (6/6 serialization_ok=true, non-ASCII 416==416) ¹ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass (6/6 serialization_ok=true, non-ASCII 417==417) ¹ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass (TV=0.074) ¹ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | — not applicable |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable |

- ¹ [DevLab Dispatch run 47452848939](https://github.com/loom-fun/loom-skills/actions/runs/47452848939), LEVEL=full, 2026-12-04; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S (DevLab X2-LA03-S03-D06), AMD Radeon 8060S Graphics (gfx1151), Ubuntu 24.04; hrx-loom `0.3.0` (hrx-system `e2c41a7`).
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Acknowledgments

Techniques in this package that came from other people's work (ideas only, no code copied):

| technique | credit |
|---|---|
| Qwen4-35B-A3B base model architecture (GDN + QSA + 256-expert MoE + PLE + MTP + Vision) | [Qwen Team (Qwen/Qwen4-35B-A3B)](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| UD-Q4_K_XL GGUF quantization, MTP Q8_0 sidecar, and mmproj-BF16 vision projector (rev 0813a7b) | [Unsloth (unsloth/Qwen4-35B-A3B-GGUF)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| Qwen4-35B-A3B graph specification, IQ4_NL PLE / Q6_K head / draft-mtp CPU & GPU reference (b1397 / 59b716523) | [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626) |
| Compact 65,536+276 Q4_0 MTP draft head, stage-bucketed dead-launch elimination, and 0-ULP butterfly HC up | [loom-fun/Qwen-Qwen4-35B-A3B-loom @ 9b00167 (Apache-2.0)](https://huggingface.co/loom-fun/Qwen-Qwen4-35B-A3B-loom) |
| Canonical JSON & non-ASCII tool serialization in chat.loom and Loom card/benchmark workflow | [loom-fun/loom-skills#1795](https://github.com/loom-fun/loom-skills/pull/1795) |
| Flash-Next / QSA / speculative decode & prefill tiling techniques | [gufo-org/gufo (MIT)](https://github.com/gufo-org/gufo) |

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills unknown; hrx-loom `0.3.0` (hrx-system `e2c41a7`); card generator `0d4b46e`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `0813a7b`, `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
- drafter: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `0813a7b`, `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`
- projector: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `0813a7b`, `mmproj-BF16.gguf`
