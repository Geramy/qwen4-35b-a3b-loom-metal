"""Decode and prefill speed of a running server, at several stream counts.

usage: python3 metal/bench.py [--url http://127.0.0.1:8080] [--streams 1 2 4 8] [--tokens 400]

Decode: N requests start together. The result is every token after each
stream's first, over the time from the earliest first token to the last end.
Each count runs once to warm up, then twice. Prefill: one-token requests, each
with a different prompt.
"""
import argparse
import json
import random
import threading
import time
import urllib.request

PROMPTS = [
    "Write a detailed history of lighthouses, starting in antiquity.",
    "Explain how a compiler turns source code into machine code, step by step.",
    "Describe the water cycle to a curious ten-year-old, with examples.",
    "Tell a long story about a cartographer who maps an unknown island.",
    "List and explain twenty facts about the planet Jupiter.",
    "Describe how bread is made, from wheat field to bakery shelf.",
    "Explain the rules and strategy of chess for a beginner.",
    "Write an essay about the invention of the printing press.",
]
WORDS = ("river stone garden window market bridge winter letter "
         "forest engine paper island candle mirror harbor copper").split()


def ask(url, model, prompt, tokens):
    """Returns (time of first text, end time, prompt tokens, output tokens)."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": tokens,
        "temperature": 0,
        "ignore_eos": True,
        "enable_thinking": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    first, usage = None, None
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            if first is None and any(c.get("delta", {}).get("content") for c in event.get("choices", [])):
                first = time.time()
    end = time.time()
    return first or end, end, usage["prompt_tokens"], usage["completion_tokens"]


def decode(url, model, count, tokens):
    results = [None] * count

    def run(i):
        results[i] = ask(url, model, PROMPTS[i % len(PROMPTS)], tokens)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if None in results:
        raise SystemExit("a request failed")
    return sum(r[3] - 1 for r in results) / (max(r[1] for r in results) - min(r[0] for r in results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--streams", type=int, nargs="*", default=[1, 2, 4, 8])
    parser.add_argument("--tokens", type=int, default=400)
    args = parser.parse_args()
    models = json.load(urllib.request.urlopen(args.url + "/v1/models", timeout=30))
    model = models["data"][0]["id"]
    for count in args.streams:
        decode(args.url, model, count, args.tokens)
        mean = sum(decode(args.url, model, count, args.tokens) for _ in range(2)) / 2
        print(f"decode, {count} stream(s): {mean:.1f} tok/s total, {mean / count:.1f} each", flush=True)
    for words in (1700, 3400, 6900):
        for attempt in range(3):
            start = time.time()
            _, end, prompt, _ = ask(args.url, model, " ".join(random.choices(WORDS, k=words)), 1)
            if attempt:
                print(f"prefill, {prompt} tokens: {prompt / (end - start):.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
