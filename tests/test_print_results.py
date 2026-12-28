import gzip
import json
import sys

import pytest

import print_results


@pytest.mark.parametrize(
    "name",
    [
        "a0_sNone.jsonl",
        "a0_sNone.jsonl.gz",
        "a1_s17_steps100.jsonl",
        "a1_s17_steps100.jsonl.gz",
    ],
)
def test_print_results_reads_rollout_names(tmp_path, monkeypatch, name):
    episode = tmp_path / "tales_Agent_name" / "GameName" / name
    episode.parent.mkdir(parents=True)
    row = {"Step": 1, "Token Usage": 25, "Normalized Score": 0.5}
    if name.endswith(".gz"):
        with gzip.open(episode, "wt") as f:
            print(json.dumps(row), file=f)
        # A stale uncompressed copy of this episode must not be counted.
        episode.with_suffix("").write_text(json.dumps(dict(row, Step=79)))
    else:
        episode.write_text(json.dumps(row))

    monkeypatch.setattr(sys, "argv", ["print_results.py", "--logs", str(tmp_path)])
    frames = []
    monkeypatch.setattr(
        print_results, "print", lambda *args: frames.extend(args), raising=False
    )
    print_results.main()

    by_environment, overall = frames
    key = ("Agent_name", name.startswith("a1"))
    assert by_environment.loc[(*key, "GameName")].to_dict() == {
        "total_tokens": 25,
        "avg_tokens_per_step": 25,
        "norm_score": 0.5,
        "nb_steps": 1,
    }
    assert overall.loc[key, ("total_tokens", "sum")] == 25
