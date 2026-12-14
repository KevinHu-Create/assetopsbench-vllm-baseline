"""Export audited repeated GPU evidence in the team's scenario bundle layout."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import statistics

from .common import digest, read_json, write_json
from .repeat import distribution, stats, TASK1_COMMIT
from .trace_summary import summarize_trace


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(root: Path, *, figures: bool = True) -> dict:
    reports, trials, pooled, depth, behavior = [], [], [], [], []
    identifiers, payloads = set(), set()
    for concurrency in (1, 4, 8):
        for cache in ("off", "on"):
            folder = root / "evidence" / f"{cache}_c{concurrency}"
            report = read_json(folder / "report.json")
            if report.get("task1_source_commit") != TASK1_COMMIT or not report.get("verified_gpu_run"):
                raise ValueError("Only verified GPU reports from the current protocol may be packaged")
            if report["config"]["cache_mode"] != cache or report["config"]["concurrency"] != concurrency:
                raise ValueError("Mislabeled cache/concurrency condition")
            if len(report["repeats_detail"]) != 5:
                raise ValueError("Five repeats are required per condition")
            identifiers.add(report["team_environment_id"])
            payloads.add(report["payload_sha256"])
            rows, wall = [], 0
            for repeat in range(1, 6):
                reset = read_json(folder / f"r{repeat}" / "cache_reset.json")
                if reset.get("success") is not True or not reset.get("before_timing"):
                    raise ValueError("Each repeat needs positive pre-timing cache isolation")
                raw = [json.loads(line) for line in (folder / f"r{repeat}" / "run_log.jsonl").read_text().splitlines()]
                if len(raw) != 60 or any(r["phase"] != "measured" or r["repeat"] != repeat or r["seq_idx"] != 0 for r in raw):
                    raise ValueError("Expected 60 real one-turn measured sessions per repeat")
                for record in raw:
                    payload = dict(record["llm_request_payload"])
                    payload.pop("stream")
                    payload.pop("stream_options")
                    if digest(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()) != report["payload_sha256"]:
                        raise ValueError("A timed payload differs from the preserved original prompt/config")
                source = read_json(folder / f"r{repeat}" / "summary.json")
                measured = stats(raw, source["wall_ms"])
                if measured != source or source != {k: v for k, v in report["repeats_detail"][repeat-1].items() if k != "repeat"}:
                    raise ValueError("Raw evidence and reported repeat statistics differ")
                rows.extend(raw)
                wall += source["wall_ms"]
                trials.append({"scenario": report["scenario"], "cache": cache, "concurrency": concurrency, "repeat": repeat,
                               "requests": len(raw), "successful": measured["ok_requests"], "failed": measured["failed_requests"],
                               "wall_seconds": source["wall_ms"]/1000, "rps_exact": measured["successful_rps"],
                               "median_ttft_ms": measured["ttft_ms"]["p50"], "p95_ttft_ms": measured["ttft_ms"]["p95"],
                               "p99_ttft_ms": measured["ttft_ms"]["p99"], "output_tokens_per_second": measured["output_tokens_per_second"],
                               "task_accuracy": measured["task_accuracy"]})
            aggregate = stats(rows, wall)
            entry = {"scenario": report["scenario"], "cache": cache, "concurrency": concurrency,
                     "requests": len(rows), "successful": aggregate["ok_requests"], "failed": aggregate["failed_requests"],
                     "rps_pooled": aggregate["successful_rps"]}
            for label, key in (("median", "p50"), ("p95", "p95"), ("p99", "p99")):
                values = [r["ttft_ms"][key] for r in report["repeats_detail"]]
                entry.update({f"{label}_ttft_ms_pooled": aggregate["ttft_ms"][key],
                              f"{label}_ttft_ms_mean": statistics.mean(values) if all(v is not None for v in values) else None,
                              f"{label}_ttft_ms_sd": statistics.stdev(values) if all(v is not None for v in values) else None})
            rps = [r["successful_rps"] for r in report["repeats_detail"]]
            entry.update(rps_mean=statistics.mean(rps), rps_sd=statistics.stdev(rps),
                         output_tokens_per_second=aggregate["output_tokens_per_second"], task_accuracy=aggregate["task_accuracy"],
                         pps_fixed=None, pps_anchored=None, team_config_confirmed=report["team_config_confirmed"])
            pooled.append(entry)
            depth.append({"scenario": report["scenario"], "cache": cache, "concurrency": concurrency, "seq_idx": 0,
                          "count": len(rows), "successful": aggregate["ok_requests"],
                          "median_ttft_ms": aggregate["ttft_ms"]["p50"], "p95_ttft_ms": aggregate["ttft_ms"]["p95"],
                          "p99_ttft_ms": aggregate["ttft_ms"]["p99"]})
            behavior.append({"scenario": report["scenario"], "cache": cache, "concurrency": concurrency,
                             "source": "timed_model_answers_not_separate_agent_rollout", "requests": len(rows),
                             "transport_successful": aggregate["ok_requests"], "format_failures": aggregate["format_failures"],
                             "task_accuracy": aggregate["task_accuracy"], "verified_proactive_completion": None,
                             "pps": None, "pps_status": "not_applicable_no_proactive_ground_truth"})
            reports.append(report)
    if len(identifiers) != 1 or None in identifiers or len(payloads) != 1:
        raise ValueError("Conditions must share one actual environment and identical model payloads")
    write_csv(root / "summary.csv", pooled)
    write_csv(root / "trials.csv", trials)
    write_csv(root / "by_depth.csv", depth)
    write_csv(root / "behavior.csv", behavior)
    protocol = root / "protocol"
    protocol.mkdir(exist_ok=True)
    write_json(protocol / "revisions.json", {"task1": TASK1_COMMIT, **read_json(root / "revision.json")})
    for name in ("environment.json", "team_candidate.json", "t4-tile-patch.json", "t4-tile-patch.diff", "t4-kernel-validation.json"):
        if not (root / name).is_file():
            continue
        shutil.copy2(root / name, protocol / name)
    shutil.copy2(root / "evidence/off_c1/fixed.jsonl", protocol / "fixed.jsonl")
    shutil.copy2(root / "evidence/off_c1/run_config.json", protocol / "measurement.json")
    profiles = {}
    for cache in ("off", "on"):
        control = read_json(root / "evidence" / f"profile_{cache}" / "profile_control.json")
        if control.get("stopped") is not True:
            raise ValueError("Profiler was not flushed")
        summaries = []
        for trace in sorted((root / "profiling" / cache / "traces").rglob("*")):
            if not trace.is_file() or not (trace.name.endswith(".json") or trace.name.endswith(".json.gz")):
                continue
            summary = summarize_trace(trace)
            if trace.name.endswith(".json"):
                compressed = trace.with_suffix(trace.suffix + ".gz")
                with trace.open("rb") as src, gzip.open(compressed, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                trace.unlink()
                summary = summarize_trace(compressed)
            summaries.append(summary)
        if not any(s["cuda_kernel_events"] > 0 for s in summaries):
            raise ValueError(f"Missing real CUDA kernel events for {cache}")
        profiles[cache] = summaries
    write_json(root / "profiling/summary.json", profiles)
    acceptance = {"complete": True, "timed_requests": sum(r["requests"] for r in pooled),
                  "timed_failures": sum(r["failed"] for r in pooled), "conditions": 6, "repeats_per_condition": 5,
                  "team_environment_id": next(iter(identifiers)), "payload_sha256": next(iter(payloads)),
                  "real_cuda_profiles": ["off", "on"], "team_config_confirmed": all(r["team_config_confirmed"] for r in reports),
                  "cross_task_comparability": "unconfirmed_pending_scenario_B_patch_and_runtime", "pps": "not_applicable"}
    write_json(root / "acceptance.json", acceptance)
    if figures:
        plot(root, pooled, profiles)
    lines = ["# Task 2 · Original IBM scenario_1 · Repeated GPU baseline", "",
             "Original model-only direct_llm prompt, unchanged; no tools or ground-truth data are added to model inputs.",
             "This is the base case, not Pump3 Scenario B. Task 1 revision: `" + TASK1_COMMIT + "`.", "",
             "- `summary.csv`: pooled request statistics plus means and sample SDs across five repeats.",
             "- `trials.csv`: each repeat's exact successful/elapsed RPS, TTFT and answer accuracy.",
             "- `by_depth.csv`: only the real seq_idx=0; the original task has no six-turn trajectory.",
             "- `behavior.csv`: original-answer accuracy, separate from HTTP success. Proactive PPS is N/A, not zero.",
             "- `evidence/`: full measured payloads, raw SSE arrival times, outputs, failures, cache-reset confirmations and server metrics.",
             "- `profiling/`: separate OFF/ON GPU traces and kernel summaries. Profiling requests are excluded from timed CSVs.",
             "- `protocol/` and `servers/`: actual versions, source hashes/patch identity, config, commands and logs.", "",
             "## Results", "", "| Cache | Concurrency | Success / requests | Pooled median TTFT (ms) | RPS | Answer accuracy |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in pooled:
        median = r['median_ttft_ms_pooled']
        lines.append(f"| {r['cache']} | {r['concurrency']} | {r['successful']} / {r['requests']} | {median if median is None else round(median,3)} | {r['rps_pooled']:.4f} | {r['task_accuracy']} |")
    lines += ["", "## Interpretation and protocol", "",
              "60 independent one-request sessions per repeat; OFF/ON × concurrency 1/4/8 × five repeats = 1,800 timed requests. Three warmup sessions per condition are excluded. Every repeat starts after a positively confirmed idle-engine cache reset. Identical original payloads are reused; no synthetic epoch or clone strings are inserted into the official prompt. OFF and ON and each profiling phase use separate server processes.", "",
              "Client TTFT includes queueing, prefill and networking through the first generated content/reasoning delta. Thread-local HTTP KeepAlive is used with no silent retries. Successful-only TTFT; failed/incomplete streams are counted separately. p95/p99 use the nearest-rank convention; medians average the middle two values. RPS pools successful requests over the sum of repeat wall times. Error bars show repeat-statistic mean ± one sample SD, not confidence intervals or pooled-median uncertainty.", "",
              "This repeated identical short-prompt workload provides an upper-reuse model baseline. Its OFF/ON benefit does not establish the benefit of caching in a proactive agent workload. Accuracy is an independent model-answer check; model-only inference cannot retrieve work-order data. Do not report successful HTTP replies as task completion.", "",
              "The documented Scenario B engine settings are matched (T4, AWQ, FP16, vLLM 0.10.2 V0/XFormers, eager, context 8192, max sequences 8, memory .85, chunked prefill off). Full cross-task environment equality is still unconfirmed: Scenario B's T4 tile patch and full dependency/driver snapshot were not provided. These outputs remain a measured environment candidate until that is checked; never combine them with the historical 0.34/4096 results as controlled comparisons.", "",
              "Trace duration sums can overlap and are not request wall time. Kernel names alone do not prove prefill/decode critical-path attribution. See profiling/summary.json and original traces for measured event counts and durations.", ""]
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")
    hashes = {str(p.relative_to(root)): digest(p.read_bytes()) for p in sorted(root.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.json"}
    write_json(root / "SHA256SUMS.json", hashes)
    return acceptance


def plot(root, rows, profiles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for cache, color in (("off", "#4977ad"), ("on", "#c16b38")):
        values = [r for r in rows if r["cache"] == cache]
        ax.errorbar([r["concurrency"] for r in values], [r["median_ttft_ms_mean"] for r in values],
                    yerr=[r["median_ttft_ms_sd"] for r in values], label=cache.upper(), color=color, marker="o", capsize=5)
    ax.set(xlabel="Client concurrency", ylabel="Median TTFT (ms)", title="Original one-turn baseline: five repeats, mean ± sample SD", xticks=[1,4,8])
    ax.legend(); fig.tight_layout(); fig.savefig(dest / "error_bars.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for r in rows:
        ax.scatter([0], [r["median_ttft_ms_pooled"]], label=f"{r['cache'].upper()} c={r['concurrency']}")
    ax.set(xlabel="Within-session request index (only index 0 exists)", ylabel="Pooled median TTFT (ms)", xticks=[0], xlim=(-.5,.5))
    ax.legend(ncol=2); fig.tight_layout(); fig.savefig(dest / "depth.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(2,1,figsize=(10,7))
    for ax, cache in zip(axes, ("off","on")):
        kernels = sorted([k for s in profiles[cache] for k in s["top_cuda_kernels"]], key=lambda k:k["duration_us"], reverse=True)[:6]
        ax.barh([str(i+1)+" "+k["name"][:72] for i,k in enumerate(kernels)][::-1], [k["duration_us"]/1000 for k in kernels][::-1])
        ax.set(title=f"{cache.upper()}: top CUDA kernels in separate profile", xlabel="Sum of kernel event durations (ms; may overlap)")
    fig.tight_layout(); fig.savefig(dest / "kernels.png", dpi=180); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(export(args.root), indent=2))


if __name__ == "__main__":
    main()
