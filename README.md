# Qwen4-35B-A3B on Apple Silicon with Loom

This repository runs Qwen4-35B-A3B on an M5 Max GPU, using a native Metal backend for
[Loom](https://github.com/ROCm/hrx-system). Loom's compiler writes Metal code (AIR) directly and uses the neural
accelerators in the M5 GPU. The server speaks the OpenAI chat API and accepts text and images.

It is an experiment: a full copy of the Loom source plus the model package, so you can build and run everything from
here. We plan to send the Metal backend upstream later.

- [Performance](#performance)
- [Build and run](#build-and-run)
- **[Loom Metal Instruction Set Reference (PDF, 131 pages)](metal/loom-metal-isa.pdf)**: how Loom programs map to Metal
  and the M5's tensor instructions, with examples

## Performance

Measured on December 6, 2026 on a MacBook Pro with an M5 Max (40 GPU cores, 128 GB), macOS 26.6.

| | |
|---|---|
| Model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Weights | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), UD-Q4_K_XL, unmodified |
| MTP draft head | Q8_0, up to 3 drafted tokens per step |
| Vision encoder | BF16 |

### Decode

Tokens per second, all streams together (per stream in brackets):

| Streams | MTP off | MTP always on | Automatic (default) |
|---|---|---|---|
| 1 | 99.7 | **145.9** | 144.5 |
| 2 | 163.5 (82) | **164.4 (82)** | **164.4 (82)** |
| 4 | **244.3 (61)** | 220.3 (55) | 240.3 (60) |
| 8 | **339.5 (42)** | 86.7 (11) | 298.3 (37) |

MTP (multi-token prediction) drafts several tokens and checks them in one step. It helps with a few streams and hurts
with many, so the default uses it for 1 to 3 streams and turns it off from 4.

Each request writes about 400 tokens of ordinary text at temperature 0. Figures are the average of two benchmark runs,
taken in turn with a minute of rest before each; a single run repeats each stream count three times. At 1 stream they
are the median over eight prompts, and speed with MTP depends on how predictable the text is. "MTP off" uses a 64k
context and the other two columns 32k, so at 4 and 8 streams "Automatic" and "MTP off" are not the same setup.

### Prefill

Tokens per second for one request with no cached prefix:

| Prompt length (tokens) | MTP off | Automatic (default) |
|---|---|---|
| 450 | 3,850 | 3,760 |
| 1,800 | 6,220 | 6,020 |
| 3,600 | **6,800** | **6,570** |
| 7,200 | 6,640 | 6,420 |

With MTP, the draft head reads the prompt too, which makes prefill slightly slower.

Short prompts, time to the first token:

| Prompt length (tokens) | MTP off | Automatic (default) |
|---|---|---|
| 28 | 47 ms | 48 ms |
| 64 | 61 ms | 62 ms |
| 122 | 71 ms | 73 ms |

### Images

The vision encoder takes 14 to 138 ms of GPU time per image, depending on its size.

## Build and run

You need:

- a Mac with an M5-family GPU. The kernels use its neural accelerators. Only the M5 Max has been tested.
- about 45 GB of free memory and 50 GB of disk space. Only a 128 GB Mac has been tested.
- macOS 26 and Xcode or its Command Line Tools
- the build tools: `brew install cmake ninja python node corepack`

```bash
git clone --depth 1 https://github.com/Geramy/qwen4-35b-a3b-loom-metal.git
cd qwen4-35b-a3b-loom-metal

metal/build.sh       # builds the server
metal/download.sh    # downloads and checks 39 GB of weights; rerun it to resume
metal/serve.sh       # starts the server on http://127.0.0.1:8080
```

Then, from another terminal:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "loom-fun-Qwen4-35B-A3B-UD-Q4_K_XL-loom",
  "messages": [{"role": "user", "content": "Why is the sky blue?"}]
}'
```

Any OpenAI-compatible client works; point it at `http://127.0.0.1:8080/v1`.

`metal/serve.sh` takes a preset:

| Preset | Context | MTP |
|---|---|---|
| `vision-mtp-32k` (default) | 32k | automatic |
| `vision-mtp-128k`, `vision-mtp-256k`, `vision-mtp-512k` | 128k to 512k | automatic |
| `vision-mtp` | 1M | automatic |
| `vision-metal` | 64k | off |

The tables above use `vision-mtp-32k` and `vision-metal`.

To measure your own machine, run `python3 metal/bench.py` while the server is up.

## Requests don't affect each other

At temperature 0, a request gets exactly the same reply whether it runs alone or beside others. Tested at 1 to 8 streams
with MTP off and automatic, with short and long prompts, images, and the prompt cache on and off.

To make this work, each prompt is read by itself: when 8 short prompts arrive at once, the last one waits about 0.4 seconds
for its first token. It doesn't hold when forcing MTP on for more than 4 streams, which no preset does.

## What is where

| Path | Contents |
|---|---|
| [`metal/qwen4-35b-a3b`](metal/qwen4-35b-a3b) | The model package: Loom programs, kernels, tokenizer |
| [`metal/package-builder`](metal/package-builder) | Scripts and kernels that turn the original AMD package into this one |
| [`metal/loom-metal-isa.pdf`](metal/loom-metal-isa.pdf) | The Metal instruction set reference |
| [`loom/src/loom/target/emit/metal`](loom/src/loom/target/emit/metal) | The compiler's Metal code generator |
| [`loom/src/loom/target/arch/metal`](loom/src/loom/target/arch/metal) | The Metal target description |
| [`runtime/src/iree/hal/driver/metal`](runtime/src/iree/hal/driver/metal) | The Metal runtime driver |

## Credits and license

Loom comes from [ROCm/hrx-system](https://github.com/ROCm/hrx-system); its own README is
[README-hrx-system.md](README-hrx-system.md). The model package is based on
[loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom), made for AMD
GPUs. The code is under the [Apache License 2.0](LICENSE), and so are the model weights.
