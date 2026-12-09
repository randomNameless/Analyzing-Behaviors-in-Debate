"""Whole pipeline with the mock backend (random answers, no model)."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_mock_pipeline(tmp_path):
    out = str(tmp_path / "mock_run")
    run("run_debate.py", "--backend", "mock", "--local_path", "sample_mmlu.jsonl", "--run_name", out)
    with open(os.path.join(out, "debates.jsonl")) as f:
        debates = [json.loads(l) for l in f]
    assert len(debates) == 6
    assert all(len(d["rounds"]) == 3 and len(d["rounds"][0]) == 4 for d in debates)
    run("analyze_changes.py", "--run", out)
    with open(os.path.join(out, "analysis.json")) as f:
        A = json.load(f)
    assert A["n_questions"] == 6
    run("annotate_reasons.py", "--run", out, "--backend", "mock")
    assert os.path.exists(os.path.join(out, "reasons.md"))


def test_demo_replay_and_live():
    assert "Majority vote: B (wrong)" in run("demo.py")
    assert "12389" in run("demo.py", "--list")
    assert "Summary" in run("demo.py", "--live", "--backend", "mock")
