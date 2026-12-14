"""Apply a narrowly scoped, source-hashed vLLM 0.10.2 T4 prefix tile fix."""
from __future__ import annotations

import argparse
import difflib
import importlib.metadata
import importlib.util
from pathlib import Path

from .common import digest, write_json

STOCK_SHA256 = "8055f9dc80be1727ac9255ac8a2e565ef08e3572325e0b69e170b2249b4b789a"
OLD = "        BLOCK_M=128,\n        BLOCK_N=64,"
NEW = "        BLOCK_M=32 if IS_TURING else 128,\n        BLOCK_N=32 if IS_TURING else 64,"


def patched_source(stock: bytes) -> bytes:
    if digest(stock) != STOCK_SHA256 or stock.count(OLD.encode()) != 1:
        raise ValueError("Unexpected vLLM source; inspect rather than applying an unverified patch")
    return stock.replace(OLD.encode(), NEW.encode(), 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/t4-tile-patch.json"))
    args = p.parse_args()
    import torch
    if importlib.metadata.version("vllm") != "0.10.2" or torch.cuda.get_device_capability() != (7,5):
        raise SystemExit("Only the pinned vLLM 0.10.2 / T4 SM75 environment is supported")
    spec = importlib.util.find_spec("vllm")
    path = Path(next(iter(spec.submodule_search_locations))) / "attention/ops/prefix_prefill.py"
    current = path.read_bytes()
    reverse = current.replace(NEW.encode(), OLD.encode(), 1) if current.count(NEW.encode()) == 1 else current
    updated = patched_source(reverse)
    if current not in (reverse, updated):
        raise ValueError("Unexpected local modifications")
    path.write_bytes(updated)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    diff = "".join(difflib.unified_diff(reverse.decode().splitlines(keepends=True), updated.decode().splitlines(keepends=True),
                    fromfile="a/vllm/attention/ops/prefix_prefill.py", tofile="b/vllm/attention/ops/prefix_prefill.py"))
    args.out.with_suffix(".diff").write_text(diff)
    write_json(args.out, {"patch_id":"task2-t4-prefix-tile32-v1", "vllm":"0.10.2", "device_capability":[7,5],
                         "file":"attention/ops/prefix_prefill.py", "stock_sha256":STOCK_SHA256,
                         "patched_sha256":digest(updated), "tile_m":32,"tile_n":32,"num_warps":4,"num_stages":1,
                         "reason":"Stock prefix prefill required 98304 bytes shared memory; T4 limit is 65536 bytes.",
                         "scope":"SM75 only; all OFF/ON and profiling runs must use the same patched source.",
                         "relation_to_scenario_B":"Independent fix; exact equality to the teammate's unpublished tile patch is unconfirmed."})
    print(f"Applied T4 tile patch: {digest(updated)}")


if __name__ == "__main__":
    main()
