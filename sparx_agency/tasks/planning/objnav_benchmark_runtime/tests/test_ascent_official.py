"""Resume bookkeeping of the ASCENT campaign, and the Qwen head that must not change an answer."""
import json

import pytest

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official import journal


def test_torn_line_is_rerun_and_the_next_append_stays_parseable(tmp_path):
    path = tmp_path / "scene.jsonl"
    path.write_text(json.dumps({"scene": "s", "episode_id": "0", "success": 1.0}) + '\n{"scene": "s", "epis')
    episodes = {"s": ["0", "1", "2"]}
    assert journal.pending(tmp_path, episodes) == {"s": ["1", "2"]}
    journal.repair(tmp_path)
    with open(path, "a") as stream:
        stream.write(json.dumps({"scene": "s", "episode_id": "1", "success": 0.0}) + "\n")
    assert journal.pending(tmp_path, episodes) == {"s": ["2"]}


def test_first_record_of_an_episode_wins(tmp_path):
    rows = [{"scene": "s", "episode_id": "0", "success": s} for s in (0.0, 1.0)]
    (tmp_path / "s.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert journal.finished(tmp_path)[("s", "0")]["success"] == 0.0


def test_cpu_qwen_head_picks_the_same_tokens_under_a_repetition_penalty():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_official import host

    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=2000, hidden_size=64, intermediate_size=64, num_hidden_layers=1,
                                      num_attention_heads=4, num_key_value_heads=4, tie_word_embeddings=False)
    model = transformers.Qwen2ForCausalLM(config).eval()
    prompts = torch.randint(0, 2000, (6, 12))

    def generate():
        return [model.generate(p[None], max_new_tokens=20, do_sample=False, repetition_penalty=1.3,
                               pad_token_id=0).tolist() for p in prompts]

    expected = generate()
    host.keep_qwen_tables_on_cpu(model)
    assert generate() == expected
