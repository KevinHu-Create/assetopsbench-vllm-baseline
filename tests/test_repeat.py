"""Contracts for repeat isolation, original prompts, legacy reset and honest statistics."""
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from task2.cache_control import CacheResetMiddleware
from task2.common import digest, load_config, write_json
from task2.fixture import fixture_server
from task2.repeat import replay_condition, distribution, stats
from task2.package import export
from task2.serve import command
from task2.environment import capture
from task2.patch_t4 import patched_source

ROOT = Path(__file__).resolve().parents[1]


class TestRepeatedBaseline(unittest.TestCase):
    def test_tile_patch_rejects_unrecognized_vendor_source(self):
        with self.assertRaisesRegex(ValueError,"Unexpected"):
            patched_source(b"BLOCK_M=128")
    def test_environment_capture_is_available_before_gpu_installation(self):
        with patch("task2.environment.shutil.which",return_value=None), \
             patch("task2.environment.platform.platform",return_value="test-platform"), \
             patch("task2.environment.platform.processor",return_value="test-cpu"), \
             patch("task2.environment.subprocess.run",return_value=SimpleNamespace(returncode=0,stdout="[]")):
            info=capture()
        self.assertFalse(info["formal_gpu_ready"])
        self.assertEqual(info["nvidia_gpus"],[])
        self.assertIn("cpu_logical_count",info["host"])
        self.assertIn("vllm",info["packages"])

    def test_original_payload_and_warmup_repeat_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            requests = root / "requests.jsonl"
            row = {"session_id":"original", "scenario_id":"scenario_1", "seq_idx":0,
                   "response_format":"integer", "messages":[{"role":"user", "content":"normal"}]}
            requests.write_text(json.dumps(row)+"\n")
            write_json(root / "manifest.json", {"requests_sha256":digest(requests.read_bytes())})
            write_json(root / "gt.json", {"scenario_1":"PRIVATE_GT"})
            config = {**load_config(ROOT / "configs/t4-v0102.json"), "warmup_sessions":2, "measured_sessions":3, "concurrency":2}
            with fixture_server() as (url,captured):
                report = replay_condition(requests, root/"gt.json", config, root/"out", url, None, repeats=2, smoke=True)
            self.assertEqual(len(captured),8)
            self.assertEqual(report["aggregate"]["total_requests"],6)
            self.assertEqual(report["measurement_kind"],"smoke")
            self.assertFalse(report["verified_gpu_run"])
            self.assertEqual(report["aggregate"]["task_accuracy"],0)
            self.assertIsNone(report["pps"])
            for r in captured:
                self.assertEqual(r["payload"]["messages"],row["messages"])
                self.assertNotIn("PRIVATE_GT",json.dumps(r))
            for repeat in (1,2):
                rows = [json.loads(x) for x in (root/f"out/r{repeat}/run_log.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows),3)
                self.assertTrue(all(r["repeat"] == repeat and r["seq_idx"] == 0 for r in rows))

    def test_legacy_command_excludes_modern_profiler_and_backend_flags(self):
        config = load_config(ROOT / "configs/t4-v0102.json")
        args = command(config,8000,Path("traces"))
        self.assertNotIn("--profiler-config",args)
        self.assertNotIn("--attention-backend",args)
        self.assertIn("--disable-frontend-multiprocessing",args)
        self.assertIn("--no-enable-chunked-prefill",args)
        self.assertEqual(args[args.index("--max-model-len")+1],"8192")

    def test_p99_nearest_rank_and_auditable_wall_denominator(self):
        self.assertEqual(distribution(list(range(1,61))), {"p50":30.5,"p95":57,"p99":60,"n":60})
        row = {"error":{"status":"ok"},"usage":{"prompt_tokens":1,"completion_tokens":1,"cached_tokens":None},
               "timing_ms":{"ttft_ms":1,"latency_ms":2,"tpot_ms":None}}
        result = stats([row],123.456789)
        self.assertEqual(result["successful_rps"],1000/result["wall_ms"])

    def test_bundle_recomputes_raw_evidence_and_keeps_pps_unavailable(self):
        # Synthetic data stays in a temporary test directory. It is never a
        # measured experiment or published GPU artifact.
        import copy
        import csv
        from task2.repeat import TASK1_COMMIT
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payload = {"model":"fixture", "messages":[{"role":"user","content":"test-only"}], "seed":42}
            signature = digest(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode())
            row = {"phase":"measured", "seq_idx":0,"error":{"status":"ok"},
                   "usage":{"prompt_tokens":100,"completion_tokens":1,"cached_tokens":None},
                   "timing_ms":{"ttft_ms":1,"latency_ms":2,"tpot_ms":None},"task_correct":False,"parse_ok":True,
                   "llm_request_payload":{**payload,"stream":True,"stream_options":{"include_usage":True}}}
            for cache in ("off","on"):
                for concurrency in (1,4,8):
                    folder=root/"evidence"/f"{cache}_c{concurrency}"
                    details=[]
                    for repeat in range(1,6):
                        data=[{**copy.deepcopy(row),"repeat":repeat,"timing_ms":{**row["timing_ms"],"ttft_ms":100 if repeat == 5 else repeat}} for _ in range(60)]
                        dest=folder/f"r{repeat}"
                        write_json(dest/"cache_reset.json",{"before_timing":True,"success":True})
                        measured=stats(data,1000)
                        write_json(dest/"summary.json",measured)
                        (dest/"run_log.jsonl").write_text("".join(json.dumps(r)+"\n" for r in data))
                        details.append({"repeat":repeat,**measured})
                    report={"task1_source_commit":TASK1_COMMIT,"verified_gpu_run":True,"team_environment_id":"test-only",
                            "payload_sha256":signature,"scenario":"test-only","config":{"cache_mode":cache,"concurrency":concurrency},
                            "repeats_detail":details,"team_config_confirmed":False}
                    write_json(folder/"report.json",report)
                    write_json(folder/"run_config.json",report)
                    (folder/"fixed.jsonl").write_text("{}\n")
                write_json(root/"evidence"/f"profile_{cache}"/"profile_control.json",{"stopped":True})
                write_json(root/"profiling"/cache/"traces/test-only.json",{"traceEvents":[{"ph":"X","cat":"kernel","name":"SYNTHETIC_TEST_FIXTURE","dur":1}]})
            for name in ("revision.json","environment.json","team_candidate.json"):
                write_json(root/name,{"synthetic_test_fixture":True})
            acceptance=export(root,figures=False)
            self.assertEqual(acceptance["timed_requests"],1800)
            self.assertFalse(acceptance["team_config_confirmed"])
            with (root/"summary.csv").open() as f:
                table=list(csv.DictReader(f))
            self.assertEqual(table[0]["median_ttft_ms_pooled"],"3.0")
            self.assertEqual(float(table[0]["median_ttft_ms_mean"]),22)
            self.assertEqual(table[0]["pps_fixed"],"")
            target=root/"evidence/off_c1/r1/cache_reset.json"
            write_json(target,{"before_timing":True,"success":False})
            with self.assertRaisesRegex(ValueError,"positive"):
                export(root,figures=False)


class TestLegacyReset(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, enabled=True, busy=False, reset_ok=True):
        sched = SimpleNamespace(get_num_unfinished_seq_groups=Mock(return_value=int(busy)), reset_prefix_cache=Mock(return_value=reset_ok))
        engine = SimpleNamespace(engine=SimpleNamespace(scheduler=[sched],cache_config=SimpleNamespace(enable_prefix_caching=enabled)))
        scope = {"type":"http","path":"/reset_prefix_cache","method":"POST","client":("127.0.0.1",1),
                 "headers":[],"query_string":b"","app":SimpleNamespace(state=SimpleNamespace(engine_client=engine))}
        events=[]
        async def send(value): events.append(value)
        with patch.dict("os.environ", {"TASK2_ENGINE_VERSION":"v0","VLLM_API_KEY":""}):
            await CacheResetMiddleware(AsyncMock())(scope,AsyncMock(),send)
        return sched,json.loads(events[-1]["body"])

    async def test_busy_and_failed_resets_are_not_false_successes(self):
        sched, result = await self.invoke(busy=True)
        self.assertFalse(result["success"])
        sched.reset_prefix_cache.assert_not_called()
        _, result = await self.invoke(reset_ok=False)
        self.assertFalse(result["success"])
        _, result = await self.invoke()
        self.assertTrue(result["success"])
        sched, result = await self.invoke(enabled=False)
        self.assertTrue(result["success"])
        self.assertTrue(result["cache_disabled"])
        sched.reset_prefix_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
