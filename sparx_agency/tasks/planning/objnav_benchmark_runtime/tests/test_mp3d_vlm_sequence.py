"""The comparison supervisor's safety/identity contracts, without services or Habitat."""
import copy
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence as seq
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_records as rec
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import vlm_sequence_runtime as rt


def candidate(ref, tag, digest, answers):
    cfg = copy.deepcopy(ref)
    m = cfg["method"]
    m["llm"].update(model=tag, reasoning_model=tag, num_gpu=None, base_url=rt.URL)
    if tag.startswith("gemma4:"):
        m["llm"]["vision_think"] = False
    m["llm_answers"]["record"] = str(answers)
    m["llm_identity"] = dict(model=tag, reasoning_model=tag, digest=digest, models={tag: {"digest": digest}})
    m["frontier_search"]["model"] = tag
    return cfg


class TestVLMSequence(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @mock.patch.dict(os.environ, LLM_ANSWERS_REPLAY="/another/run", LLM_VISION_THINK="1", LLM_BASE_URL="http://localhost:11434")
    def test_only_explicit_local_inference(self):
        for tag, parallel, think in zip(rt.TAGS, [2, 2, 1], [None, "0", "0"]):
            env = rt.environment(self.root, tag, self.root / "answers")
            self.assertEqual((env["LLM_MODEL"], env.get("LLM_VISION_THINK")), (tag, think))
            self.assertEqual((int(env["OLLAMA_NUM_PARALLEL"]), env["LLM_ANSWERS_REPLAY"]), (parallel, ""))
            self.assertEqual((env["LLM_BASE_URL"], env["OLLAMA_MODE"]), (rt.URL, "external"))
            self.assertNotEqual(rt.PORT, 11434)
            self.assertEqual((env["PERCEPTION"], env["YOLO_VRAM_MIB"], env["SEGMENTATION"]), ("ground-truth", "0", "0"))
            self.assertEqual((env["LLM_NUM_CTX"], env["OLLAMA_CONTEXT_LENGTH"], env["LLM_MAX_TOKENS"]), ("4096", "4096", "32"))

    def test_admission_uses_hot_card_ram_cpu_and_request_queue(self):
        self.assertEqual(rt.admission(24564, 16479, 7580, 50000, 24, 1), 3)  # measured 26B
        self.assertEqual(rt.admission(24564, 7867, 16200, 49000, 24, 2), 5)  # RAM-bound
        self.assertEqual(rt.admission(24564, 5000, 18000, 80000, 2, 2), 1)
        self.assertEqual(rt.admission(24564, 5000, 18000, 80000, 24, 1), 4)
        with self.assertRaisesRegex(ValueError, "no safe"):
            rt.admission(24564, 21000, 3000, 49000, 24, 1)

    def test_explicit_gpu_service_rejects_cpu_partial_offload_and_a_different_model(self):
        tag = 'qwen2.5vl:3b'
        model = dict(name=tag, digest='pinned', size=1000, size_vram=1000, context_length=4096)
        with mock.patch.object(rt, 'api', return_value={'models': [model]}) as api:
            self.assertEqual(rt.resident_gpu_model(tag, 'pinned', port=11434), model)
            api.assert_called_with('/api/ps', port=11434)
            for vram in (0, 900):
                api.return_value = {'models': [dict(model, size_vram=vram)]}
                with self.assertRaisesRegex(ValueError, 'not fully GPU-resident'):
                    rt.resident_gpu_model(tag, 'pinned', port=11434)
            api.return_value = {'models': [dict(model, digest='different')]}
            with self.assertRaisesRegex(ValueError, 'wrong model'):
                rt.resident_gpu_model(tag, 'pinned', port=11434)

    def test_resume_refuses_foreign_or_retagged_stage(self):
        tag = rt.TAGS[0]
        out, answers = rec.stage_dir(self.root, tag), self.root / "answers"
        answers.mkdir()
        (answers / "foreign").touch()
        with self.assertRaisesRegex(ValueError, "unowned"):
            rec.own_stage(out, answers, tag, "first")
        (answers / "foreign").unlink()
        rec.own_stage(out, answers, tag, "first")
        rec.own_stage(out, answers, tag, "first")
        with self.assertRaisesRegex(ValueError, "changed"):
            rec.own_stage(out, answers, tag, "another")

    def test_resume_saves_only_torn_tail(self):
        shard = self.root / "scene/shard_0"
        shard.mkdir(parents=True)
        journal = shard / "episodes.jsonl"
        committed, torn = '{"untouched":true}\n', '{"interrupted":'
        journal.write_text(committed + torn)
        rec.repair_tails(self.root)
        rec.repair_tails(self.root)
        self.assertEqual(journal.read_text(), committed)
        self.assertEqual([p.read_text() for p in shard.glob("episodes.torn-*")], [torn])
        for path in (shard, shard.parent):
            rec.save(path / "progress.json", {"done": 1, "overall": {"agent_errors": 0}})
        self.assertEqual(rec.progress(self.root), (1, 0))  # don't count the merged scene again

    def test_entire_method_is_frozen_except_allowed_model_fields(self):
        ref = rec.read(seq.REPO / rec.REFERENCE / "run.json")["config"]
        tag = rt.TAGS[2]
        cfg = candidate(ref, tag, "digest", self.root)
        rec.check_config(cfg, ref, tag, "digest", self.root)
        cfg["method"]["llm"]["vision_think"] = True
        with self.assertRaisesRegex(ValueError, "llm"):
            rec.check_config(cfg, ref, tag, "digest", self.root)
        cfg = candidate(ref, tag, "digest", self.root)
        cfg["method"]["allow_stair_traversal"] = True
        with self.assertRaisesRegex(ValueError, "allow_stair_traversal"):
            rec.check_config(cfg, ref, tag, "digest", self.root)

    @mock.patch.object(seq, "launch", side_effect=AssertionError("a completed arm loaded a model"))
    def test_complete_skip_checks_actual_reference_identifiers(self, _launch):
        tag, digest = rt.TAGS[0], "test-digest"
        out = rec.stage_dir(self.root, tag)
        answers = self.root / "answers" / out.name
        reference = seq.REPO / rec.REFERENCE
        rec.own_stage(out, answers, tag, "manifest")
        (out / "served-digest.txt").write_text(digest)
        rec.save(out / "campaign_summary.json", {"complete": False})
        self.assertIsNone(rec.result(out, reference, tag, digest, answers))
        summary = rec.read(reference / "campaign_summary.json")
        rec.save(out / "campaign_summary.json", summary)
        with self.assertRaisesRegex(ValueError, "found 0"):
            rec.result(out, reference, tag, digest, answers)
        cfg = candidate(rec.read(reference / "run.json")["config"], tag, digest, answers)
        by_scene = {}
        with (reference / "episodes.csv").open() as stream:
            for row in csv.DictReader(stream):
                by_scene.setdefault(row["scene_id"], []).append(row)
        for scene, rows in by_scene.items():
            (out / scene).mkdir()
            rec.save(out / scene / "run.json", {"config": cfg})
            (out / scene / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(seq.stage(self.root, seq.REPO, tag, "manifest"), summary["overall"])
        path = next(out.glob("*/episodes.jsonl"))
        rows = path.read_text().splitlines()
        rows[-1] = rows[0]  # correct count, one duplicate and one missing
        path.write_text("\n".join(rows) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            seq.stage(self.root, seq.REPO, tag, "manifest")

    @mock.patch.object(rt, "snapshot", return_value=seq.REPO)
    @mock.patch.object(rt, "manifest_sha256", side_effect=lambda tag: tag)
    def test_sequence_stops_at_failed_arm(self, _manifest, _snapshot):
        baseline = rec.read(seq.REPO / rec.REFERENCE / "campaign_summary.json")["overall"]
        with mock.patch.object(seq, "stage", side_effect=[baseline, ValueError("bad preflight")]) as stage:
            with self.assertRaisesRegex(ValueError, "bad preflight"):
                seq.supervise(self.root)
        self.assertEqual([call.args[2] for call in stage.call_args_list], list(rt.TAGS[:2]))
        self.assertEqual(rec.read(self.root / "status.json")["phase"], "failed")
