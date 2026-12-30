#!/usr/bin/env python3
"""Evaluate an OpenAI-compatible decision model on the 811-query OOD benchmark in juan/bench."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

SYS_ES = "Eres un motor de decisiones. Responde exactamente un único token de las opciones permitidas."
SYS_EN = "You are a decision engine. Reply with exactly one token from the allowed options."


def valid_tokens_for(row: dict[str, Any]) -> list[str]:
    qtype = row["type"]
    lang = row.get("lang", "en")
    if qtype == "bool":
        return ["YES", "NO"] if lang == "en" else ["SI", "NO"]
    if qtype == "bool_abstain":
        return ["YES", "NO", "?"] if lang == "en" else ["SI", "NO", "?"]
    crit = row.get("criteria") or {}
    return list(crit.keys())


def normalize_token(raw: str, valid: list[str]) -> str:
    s = (raw or "").strip()
    if s in valid:
        return s
    first = s.split()[0].strip(".,:;!?\"'()[]{}") if s.split() else ""
    if first in valid:
        return first
    up = first.upper()
    if up in valid:
        return up
    if up == "SÍ" and "SI" in valid:
        return "SI"
    if s.startswith("?") and "?" in valid:
        return "?"
    return s


class RateLimiter:
    def __init__(self, rps: float):
        self.interval = 1.0 / rps if rps > 0 else 0.0
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self) -> None:
        if self.interval <= 0:
            return
        with self.lock:
            now = time.monotonic()
            if now < self.next_t:
                delay = self.next_t - now
                self.next_t += self.interval
            else:
                delay = 0.0
                self.next_t = now + self.interval
        if delay > 0:
            time.sleep(delay)


def call_one(
    base_url: str,
    api_key: str,
    model: str,
    row: dict[str, Any],
    reasoning_effort: str | None,
    use_logprobs: bool,
    limiter: RateLimiter,
    max_tokens: int,
) -> dict[str, Any]:
    lang = row.get("lang", "en")
    sys_msg = SYS_EN if lang == "en" else SYS_ES
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": row["prompt"]},
        ],
        "temperature": 0.0,
        "max_completion_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if use_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 20

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err = ""
    for attempt in range(4):
        limiter.wait()
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            ch = data["choices"][0]
            msg = ch.get("message") or {}
            content = (msg.get("content") or "").strip()
            rc = (msg.get("reasoning_content") or "").strip()
            raw = content if content else rc
            valid = valid_tokens_for(row)
            pred = normalize_token(raw, valid)
            exact_valid = content in valid
            fmt_ok = pred in valid
            return {
                "id": row["id"],
                "task": row["task"],
                "expected": row["expected"],
                "pred": pred,
                "raw": raw,
                "content_empty": not bool(content),
                "exact_valid": exact_valid,
                "format_ok": fmt_ok,
                "correct": pred == row["expected"],
                "latency_s": dt,
                "error": None,
            }
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "replace")[:300]
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            break
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))

    return {
        "id": row["id"],
        "task": row["task"],
        "expected": row["expected"],
        "pred": "",
        "raw": "",
        "content_empty": True,
        "exact_valid": False,
        "format_ok": False,
        "correct": False,
        "latency_s": 0.0,
        "error": last_err,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default=os.environ.get("NAN_API_KEY", "local"))
    p.add_argument("--api-key-file", default="")
    p.add_argument("--dataset", default=str(Path(__file__).parent / "eval_ood_811.json"))
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--reasoning-effort", default="none")
    p.add_argument("--rps", type=float, default=4.5)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-tokens", type=int, default=4)
    p.add_argument("--logprobs", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    api_key = Path(args.api_key_file).read_text().strip() if args.api_key_file else args.api_key
    rows = json.loads(Path(args.dataset).read_text())
    if args.limit > 0:
        rows = rows[: args.limit]

    re_effort = None if args.reasoning_effort == "omit" else args.reasoning_effort
    limiter = RateLimiter(args.rps)

    # Probe 1 row first so any unsupported parameter fails fast.
    probe = call_one(args.base_url, api_key, args.model, rows[0], re_effort, args.logprobs, limiter, args.max_tokens)
    print(f"Probe row 0: pred={probe['pred']!r} expected={probe['expected']!r} raw={probe['raw']!r} content_empty={probe['content_empty']} err={probe['error']}", flush=True)
    if probe["error"]:
        raise SystemExit(f"Probe failed: {probe['error']}")

    t0 = time.perf_counter()
    out_rows: list[dict[str, Any]] = [probe]
    rest = rows[1:]
    done = 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(call_one, args.base_url, api_key, args.model, r, re_effort, args.logprobs, limiter, args.max_tokens)
            for r in rest
        ]
        for fut in concurrent.futures.as_completed(futs):
            out_rows.append(fut.result())
            done += 1
            if done % 100 == 0 or done == len(rows):
                ok_so_far = sum(1 for x in out_rows if x["correct"])
                errs = sum(1 for x in out_rows if x["error"])
                print(f"  progress {done}/{len(rows)} acc={ok_so_far/done:.4f} errs={errs} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    wall = time.perf_counter() - t0
    out_rows.sort(key=lambda x: x["id"])
    n = len(out_rows)
    http_errors = sum(1 for x in out_rows if x["error"])
    correct = sum(1 for x in out_rows if x["correct"])
    fmt_ok = sum(1 for x in out_rows if x["format_ok"])
    exact_ok = sum(1 for x in out_rows if x["exact_valid"])
    content_empty = sum(1 for x in out_rows if x["content_empty"])
    lats = sorted(x["latency_s"] for x in out_rows if x["error"] is None)

    by_task: dict[str, Any] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in out_rows:
        grouped[x["task"]].append(x)
    for task, items in sorted(grouped.items()):
        tn = len(items)
        by_task[task] = {
            "n": tn,
            "accuracy": round(sum(1 for i in items if i["correct"]) / tn, 4),
            "format_rate": round(sum(1 for i in items if i["format_ok"]) / tn, 4),
            "exact_1tok_rate": round(sum(1 for i in items if i["exact_valid"]) / tn, 4),
        }

    report = {
        "tag": args.tag,
        "model": args.model,
        "reasoning_effort": re_effort,
        "wall_seconds": round(wall, 2),
        "decisions_per_sec": round(n / wall, 2) if wall > 0 else 0.0,
        "completed": n - http_errors,
        "http_errors": http_errors,
        "content_empty_count": content_empty,
        "overall": {
            "n": n,
            "accuracy": round(correct / n, 4),
            "format_rate": round(fmt_ok / n, 4),
            "exact_1tok_rate": round(exact_ok / n, 4),
        },
        "latency_s": {
            "p50": round(lats[len(lats) // 2], 4) if lats else 0.0,
            "p95": round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 4) if lats else 0.0,
            "mean": round(statistics.mean(lats), 4) if lats else 0.0,
        },
        "by_task": by_task,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
