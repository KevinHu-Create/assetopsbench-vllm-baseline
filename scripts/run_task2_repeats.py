"""Run OFF/ON x concurrency 1/4/8 x five repeats, then separate GPU profiles."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from task2.common import load_config, read_json, write_json
from task2.environment import capture
from task2.repeat import replay_condition
from task2.team import INFERENCE_KEYS, EXTENDED_KEYS, validate


def launch(root, config, profile_path, out, trace_dir):
    out.mkdir(parents=True)
    config_path = out / "config.json"
    write_json(config_path, config)
    args = [sys.executable, "-m", "task2.serve", "--config", str(config_path.resolve()), "--team-profile", str(profile_path.resolve()),
            "--out", str(out.resolve()), "--trial"]
    if trace_dir:
        args += ["--profile-dir", str(trace_dir.resolve())]
    log = (out / "launcher.log").open("w")
    server = subprocess.Popen(args, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 1900
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited; inspect {out}/server.log")
            try:
                if read_json(out / "manifest.json")["state"] == "ready":
                    return server, log
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(2)
        raise TimeoutError("vLLM startup timed out")
    except BaseException:
        stop(server, log)
        raise


def stop(server, log):
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/task2-refresh"))
    parser.add_argument("--config", type=Path, default=Path("configs/t4-v0102.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Choose an empty output directory")
    config = load_config(args.config)
    if config.get("engine_version") != "v0":
        raise SystemExit("This refresh uses the v0.10.2 shared-protocol candidate")
    requests, gt = root / "workloads/original/requests.jsonl", root / "workloads/original/gt.json"
    if not all(p.is_file() for p in (requests, gt, requests.parent / "manifest.json")):
        raise SystemExit("Prepare the pinned original workload with scripts/prepare_original.sh before launching the GPU service")
    info = capture()
    gpus = list(csv.reader(info["nvidia_gpus"]))
    if len(gpus) != 1 or gpus[0][0].strip() != "Tesla T4" or int(gpus[0][1]) != 15360:
        raise SystemExit("Expected one Tesla T4 15360 MiB; do not substitute another GPU")
    profile = {"profile_version": 2, "status": "locked", "scope": "candidate", "applies_to_tasks": [2, 3, 4],
               "gpu": {"name": "Tesla T4", "memory_mib": 15360, "count": 1}, "host": info["host"],
               "software": {**info["packages"], "python": info["python"], "driver_version": gpus[0][2].strip(),
                            "cuda_runtime": info["torch_cuda_runtime"], "vllm_source_sha256": info["vllm_source_sha256"]},
               "inference": {k: config[k] for k in INFERENCE_KEYS + EXTENDED_KEYS},
               "note": "Matches documented Scenario B settings; teammate tile patch and full runtime have not been supplied. Cross-task environment equality is unconfirmed."}
    validate(profile, config, info, allow_trial=True)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "environment.json", info)
    patch_evidence = root / "outputs/t4-tile-patch.json"
    if not patch_evidence.is_file():
        raise SystemExit("Apply and record task2.patch_t4 before the repeated experiment")
    if read_json(patch_evidence)["patched_sha256"] != info["vllm_source_sha256"].get("attention/ops/prefix_prefill.py"):
        raise SystemExit("Installed attention source does not match the recorded T4 tile patch")
    import shutil
    shutil.copy2(patch_evidence, out / "t4-tile-patch.json")
    shutil.copy2(patch_evidence.with_suffix(".diff"), out / "t4-tile-patch.diff")
    validation = read_json(root / "outputs/t4-kernel-validation.json")
    if validation.get("passed") is not True or validation.get("patch_sha256") != read_json(patch_evidence)["patched_sha256"]:
        raise SystemExit("A successful matching GPU attention-kernel validation is required")
    write_json(out / "t4-kernel-validation.json", validation)
    profile_path = out / "team_candidate.json"
    write_json(profile_path, profile)
    write_json(out / "revision.json", {"task2_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=root).strip(),
                                     "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, cwd=root).strip())})
    for phase in ("timed", "profile"):
        for mode in ("off", "on"):
            cfg = {**config, "cache_mode": mode}
            server_dir = out / "servers" / f"{phase}-{mode}"
            trace_dir = out / "profiling" / mode / "traces" if phase == "profile" else None
            server, log = launch(root, cfg, profile_path, server_dir, trace_dir)
            try:
                for concurrency in ((1, 4, 8) if phase == "timed" else (1,)):
                    run_cfg = {**cfg, "concurrency": concurrency, "measured_sessions": 4 if phase == "profile" else 60}
                    dest = out / "evidence" / (f"{mode}_c{concurrency}" if phase == "timed" else f"profile_{mode}")
                    print(f"RUN {phase} cache={mode} concurrency={concurrency}", flush=True)
                    replay_condition(requests, gt, run_cfg, dest, "http://127.0.0.1:8000/v1", server_dir / "manifest.json",
                                     repeats=1 if phase == "profile" else 5, profile=phase == "profile", trial=True)
            finally:
                stop(server, log)
    subprocess.run([sys.executable, "-m", "task2.package", str(out)], check=True, cwd=root)


if __name__ == "__main__":
    main()
