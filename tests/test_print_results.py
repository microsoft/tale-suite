import gzip
import json
import sys

import pandas as pd
import pytest

import print_results


@pytest.mark.parametrize("name", ["a0_sNone.jsonl", "a0_sNone.jsonl.gz", "a1_s17_steps100.jsonl", "a1_s17_steps100.jsonl.gz"])
def test_print_results_reads_rollout_names(tmp_path, monkeypatch, capsys, name):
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
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print_results.main()

    report = capsys.readouterr().out
    assert "GameName" in report and "Agent_name" in report
    assert "0.5" in report and "25" in report
    assert "40.0" not in report  # Mean steps would be (79 + 1) / 2.
