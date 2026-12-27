import json
import sys

import pytest

import judge

URDU = "\u06cc\u06c1 \u0627\u0631\u062f\u0648 \u06c1\u06d2"


def test_parse_reads_json_inside_other_text():
    got = judge.parse('Here: {"task": 3, "fluency": 4, "language": 5, "reason": "ok"} done')
    assert got == {"task": 3, "fluency": 4, "language": 5, "reason": "ok"}


@pytest.mark.parametrize("text", [
    "no json", "{broken", '{"task": 3, "fluency": 4}', '{"task": 9, "fluency": 4, "language": 5}'])
def test_parse_rejects_bad_replies(text):
    assert judge.parse(text) is None


def test_right_language():
    assert judge.right_language(URDU, "ur")
    assert not judge.right_language(URDU, "en")
    assert judge.right_language("plain English", "en")
    assert not judge.right_language("123", "en")


def test_openai_backend_needs_its_settings(monkeypatch):
    monkeypatch.delenv("JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["judge.py", "--backend", "openai"])
    with pytest.raises(SystemExit):
        judge.main()


def test_interrupted_resume_keeps_earlier_scores(tmp_path, monkeypatch):
    """Rows 0-19 are new, 20-24 were scored before; stop right after the first partial save."""
    score = {"task": 4, "fluency": 4, "language": 4, "reason": ""}
    rows = [{"system": "s", "id": i, "lang": "en", "task": "qa_en", "prompt": "p", "response": "answer"}
            for i in range(25)]
    judge.write_jsonl(tmp_path / "generations.jsonl", rows)
    judge.write_jsonl(tmp_path / "judged.jsonl", [{**r, "judge": score} for r in rows[20:]])
    monkeypatch.setattr(judge, "RUNS", tmp_path)
    monkeypatch.setattr(judge, "ask_colab", lambda prompt, model: json.dumps(score))
    monkeypatch.setattr(sys, "argv", ["judge.py"])
    save = judge.write_jsonl

    def save_then_stop(path, data):
        save(path, data)
        raise KeyboardInterrupt

    monkeypatch.setattr(judge, "write_jsonl", save_then_stop)
    with pytest.raises(KeyboardInterrupt):
        judge.main()
    assert all(r["judge"] for r in judge.read_jsonl(tmp_path / "judged.jsonl"))
