"""Launch a pinned vLLM service and record the actual process configuration.

Run on the NVIDIA GPU host, in a dedicated environment. This does not provision
cloud resources. The process remains in the foreground; Ctrl-C stops the child.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .common import load_config, read_json, write_json
from .team import validate as validate_team
from .environment import capture
from .http import json_endpoint


def command(config: dict, port: int, profile_dir: Path | None) -> list[str]:
    if config.get("engine_version") == "v0":
        args = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", config["model"],
                "--revision", config["revision"], "--tokenizer-revision", config["revision"],
                "--host", "127.0.0.1", "--port", str(port), "--dtype", "half", "--quantization", "awq",
                "--load-format", config["load_format"], "--tensor-parallel-size", str(config["tensor_parallel_size"]),
                "--max-model-len", str(config["max_model_len"]), "--max-num-batched-tokens", str(config["max_num_batched_tokens"]),
                "--max-num-seqs", str(config["max_num_seqs"]), "--gpu-memory-utilization", str(config["gpu_memory_utilization"]),
                "--swap-space", str(config["swap_space_gb"]), "--cpu-offload-gb", str(config["cpu_offload_gb"]),
                "--seed", str(config["seed"]), "--disable-frontend-multiprocessing",
                "--middleware", "task2.cache_control.CacheResetMiddleware",
                "--enable-prefix-caching" if config["cache_mode"] == "on" else "--no-enable-prefix-caching",
                "--enable-chunked-prefill" if config["enable_chunked_prefill"] else "--no-enable-chunked-prefill"]
        if config["enforce_eager"]:
            args.append("--enforce-eager")
        return args
    args = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", config["model"],
            "--revision", config["revision"], "--tokenizer-revision", config["revision"],
            "--dtype", config["dtype"], "--tensor-parallel-size", str(config["tensor_parallel_size"]),
            "--max-model-len", str(config["max_model_len"]),
            "--gpu-memory-utilization", str(config["gpu_memory_utilization"]),
            "--max-num-seqs", str(config["max_num_seqs"]), "--seed", str(config["seed"]),
            "--generation-config", "vllm", "--enable-request-id-headers",
            "--middleware", "task2.cache_control.CacheResetMiddleware",
            "--host", "127.0.0.1", "--port", str(port),
            "--enable-prefix-caching" if config["cache_mode"] == "on" else "--no-enable-prefix-caching"]
    args += ["--quantization", config["quantization"], "--attention-backend", config["attention_backend"]]
    if config["enforce_eager"]:
        args.append("--enforce-eager")
    if profile_dir:
        args += ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": str(profile_dir.resolve()),
                    "torch_profiler_with_stack": False, "torch_profiler_record_shapes": False})]
    return args


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    p.add_argument("--team-profile", type=Path, default=Path("configs/team_environment.json"))
    p.add_argument("--out", type=Path, default=Path("outputs/server-off"))
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--profile-dir", type=Path)
    p.add_argument("--trial", action="store_true", help="Explicitly label an unconfirmed candidate environment")
    p.add_argument("--print-only", action="store_true")
    args = p.parse_args()
    config = load_config(args.config)
    cmd = command(config, args.port, args.profile_dir)
    if args.print_only:
        import shlex
        print(shlex.join(cmd))
        return
    info = capture()
    if not info["formal_gpu_ready"]:
        raise SystemExit("An NVIDIA GPU and installed vLLM are required; see task2.environment")
    if info["packages"]["vllm"] != config["vllm_version"]:
        raise SystemExit("Installed vLLM version does not match the pinned configuration")
    team_profile = read_json(args.team_profile)
    team_id = validate_team(team_profile, config, info, allow_trial=args.trial)
    # Refuse an occupied endpoint; never record another process as our service.
    import socket
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", args.port)) == 0:
            raise SystemExit("Port is already in use. Stop the old service before changing cache mode.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.profile_dir:
        args.profile_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"state": "starting", "config": config, "team_environment": team_profile, "team_environment_id": team_id, "trial": args.trial, "command": cmd, "environment": info,
                "profile_dir": str(args.profile_dir.resolve()) if args.profile_dir else None,
                "base_url": f"http://127.0.0.1:{args.port}/v1"}
    write_json(args.out / "manifest.json", manifest)
    env = dict(os.environ, VLLM_NO_USAGE_STATS="1", VLLM_SERVER_DEV_MODE="0")
    if config.get("engine_version") == "v0":
        env.update(VLLM_USE_V1="0", VLLM_ATTENTION_BACKEND="XFORMERS", OMP_NUM_THREADS=str(config["omp_num_threads"]),
                   HF_HUB_DISABLE_XET="1", VLLM_ENGINE_ITERATION_TIMEOUT_S="300", TASK2_ENGINE_VERSION="v0")
        env.pop("VLLM_TORCH_PROFILER_DIR", None)
        if args.profile_dir:
            env["VLLM_TORCH_PROFILER_DIR"] = str(args.profile_dir.resolve())
    manifest["environment_overrides"] = {k: env[k] for k in ("VLLM_USE_V1", "VLLM_ATTENTION_BACKEND", "OMP_NUM_THREADS", "VLLM_TORCH_PROFILER_DIR") if k in env}
    write_json(args.out / "manifest.json", manifest)
    with (args.out / "server.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        manifest["pid"] = child.pid
        def stop_child():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        try:
            deadline = time.monotonic() + 1800
            while child.poll() is None and time.monotonic() < deadline:
                try:
                    models = json_endpoint(manifest["base_url"] + "/models")
                    version = json_endpoint(manifest["base_url"].removesuffix("/v1") + "/version")
                    if config["model"] in {m["id"] for m in models["data"]}:
                        manifest.update(state="ready", served_models=models, server_version=version)
                        write_json(args.out / "manifest.json", manifest)
                        print(f"Ready: {manifest['base_url']}; manifest: {args.out / 'manifest.json'}", flush=True)
                        break
                except (OSError, ValueError, KeyError):
                    pass
                time.sleep(2)
            else:
                raise RuntimeError("vLLM failed to become ready; inspect server.log")
            child.wait()
        except KeyboardInterrupt:
            pass
        finally:
            stop_child()
            manifest.update(state="stopped", exit_code=child.returncode)
            write_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
