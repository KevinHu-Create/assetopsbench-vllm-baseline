"""Repeated, cache-isolated replay of the unchanged original Task 2 prompt.

This adapter scores integer answers separately from transport success. The
proactive framework's action-JSON parser is not valid for the IBM direct_llm task.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

from .benchmark import load_sessions, summarize, validate_server
from .client import StreamClient
from .common import digest, read_json, write_json
from .http import endpoint, reset_prefix_cache

TASK1_COMMIT = "7902d637ba8f7c300d52d338b9fd19b4921967f0"


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)
    def p(fraction):
        return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)] if ordered else None
    return {"p50": ((ordered[(len(ordered)-1)//2] + ordered[len(ordered)//2])/2) if ordered else None,
            "p95": p(.95), "p99": p(.99), "n": len(ordered)}


def stats(rows: list[dict], wall_ms: float) -> dict:
    wall_ms = round(wall_ms, 3)  # retained precision is also the auditable RPS denominator
    result = summarize(rows, wall_ms)
    for key in ("ttft_ms", "latency_ms", "tpot_ms"):
        values = [r["timing_ms"][key] for r in rows if r["error"]["status"] == "ok" and r["timing_ms"].get(key) is not None]
        result[key].update(distribution(values))
    return result


def replay_condition(requests: Path, gt_path: Path, config: dict, out: Path,
                     base_url: str, manifest_path: Path | None, *, repeats: int = 5,
                     profile: bool = False, trial: bool = False, smoke: bool = False) -> dict:
    if repeats < 1 or (profile and repeats != 1):
        raise ValueError("Use positive repeats, or one short profiling repeat")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty evidence directory")
    sessions = load_sessions(requests)
    if len(sessions) != 1 or len(sessions[0]) != 1 or sessions[0][0].get("response_format") != "integer":
        raise ValueError("This experiment is the original one-turn integer-answer baseline")
    source_manifest = read_json(requests.parent / "manifest.json")
    if source_manifest["requests_sha256"] != digest(requests.read_bytes()):
        raise ValueError("Source request hash mismatch")
    manifest = read_json(manifest_path) if manifest_path else None
    if not smoke:
        if not manifest:
            raise ValueError("A ready GPU server manifest is required")
        validate_server(config, manifest, base_url, trial=trial)
        if profile != bool(manifest.get("profile_dir")):
            raise ValueError("Timed and profiled runs must use separate server launches")
    if profile and smoke:
        raise ValueError("A fake transport cannot produce a GPU profile")
    out.mkdir(parents=True, exist_ok=True)
    row = sessions[0][0]
    ground_truth = str(read_json(gt_path)[row["scenario_id"]])
    payload = {"model": config["model"], "messages": row["messages"], "temperature": config["temperature"],
               "max_tokens": config["max_tokens"], "seed": config["seed"]}
    run_id = uuid.uuid4().hex
    meta = {"schema_version": "4.0", "measurement_kind": "smoke" if smoke else "trial_profile" if profile and trial else "profile" if profile else "gpu_compatibility_trial" if trial else "gpu_baseline",
            "verified_gpu_run": not smoke, "team_config_confirmed": not (smoke or trial),
            "task1_source_commit": TASK1_COMMIT, "config": config, "server_manifest": manifest,
            "team_environment_id": manifest.get("team_environment_id") if manifest else None,
            "source_manifest": source_manifest, "workload_sha256": digest(requests.read_bytes()),
            "payload_sha256": digest(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()),
            "scenario": "IBM_scenario_1_direct_llm", "seq_idx": 0,
            "timing_definition": "Client monotonic before HTTP send through final SSE/HTTP drain; thread-local KeepAlive; no automatic retries; first content or reasoning delta is TTFT; role-only/usage-only excluded.",
            "cache_isolation": "Positive idle-engine reset after warmup and immediately before every repeat; no prompt tags; a separate process for each cache mode and for profiling.",
            "pps": None, "pps_reason": "Original direct_llm task has no proactive need/time-window ground truth; PPS is not applicable."}
    write_json(out / "run_config.json", meta)
    (out / "fixed.jsonl").write_bytes(requests.read_bytes())
    client = StreamClient(base_url, config["timeout_seconds"], os.environ.get("VLLM_API_KEY", ""), keep_alive=True)
    def job(index, repeat, phase):
        request_id = f"t2-{run_id}-{phase}-{repeat}-{index}"
        result = client.generate(payload, request_id)
        text = result["raw_response"].strip()
        result.update(request_id=request_id, session_id=f"ibm-scenario-1-copy-{index:03d}",
                      scenario_id=row["scenario_id"], seq_idx=0, repeat=repeat, phase=phase,
                      cache_mode=config["cache_mode"], concurrency=config["concurrency"],
                      team_environment_id=meta["team_environment_id"],
                      llm_request_payload={**payload, "stream": True, "stream_options": {"include_usage": True}},
                      parse_ok=bool(re.fullmatch(r"-?\d+", text)),
                      task_correct=(text == ground_truth) if result["error"]["status"] == "ok" else None)
        return result
    def log_rows(path, rows):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    detail, all_rows = [], []
    started_profile = False
    try:
        with ThreadPoolExecutor(max_workers=config["concurrency"]) as pool:
            warmup = list(pool.map(lambda i: job(i, 0, "warmup"), range(config["warmup_sessions"])))
            log_rows(out / "warmup_log.jsonl", warmup)
            if any(r["error"]["status"] != "ok" for r in warmup):
                raise RuntimeError("Warmup failed; see warmup_log.jsonl")
            for repeat in range(1, repeats + 1):
                folder = out / f"r{repeat}"
                folder.mkdir()
                reset = {"success": False, "smoke": True} if smoke else reset_prefix_cache(base_url)
                write_json(folder / "cache_reset.json", {"before_timing": True, **reset})
                if profile:
                    endpoint(base_url.removesuffix("/v1") + "/start_profile", "POST")
                    started_profile = True
                if not smoke:
                    (folder / "metrics_before.prom").write_bytes(endpoint(base_url.removesuffix("/v1") + "/metrics"))
                t0 = time.perf_counter_ns()
                rows = list(pool.map(lambda i: job(i, repeat, "profile" if profile else "measured"), range(config["measured_sessions"])))
                wall_ms = (time.perf_counter_ns() - t0) / 1e6
                # Serialization, metric scraping, cache reset and profiler flush are outside wall time.
                log_rows(folder / "run_log.jsonl", rows)
                if not smoke:
                    (folder / "metrics_after.prom").write_bytes(endpoint(base_url.removesuffix("/v1") + "/metrics"))
                aggregate = stats(rows, wall_ms)
                write_json(folder / "summary.json", aggregate)
                detail.append({"repeat": repeat, **aggregate})
                all_rows.extend(rows)
    finally:
        client.close()
        if started_profile:
            endpoint(base_url.removesuffix("/v1") + "/stop_profile", "POST", timeout=1800)
            write_json(out / "profile_control.json", {"stopped": True})
    report = {**meta, "repeats_detail": detail,
              "aggregate": stats(all_rows, sum(r["wall_ms"] for r in detail))}
    write_json(out / "report.json", report)
    return report
