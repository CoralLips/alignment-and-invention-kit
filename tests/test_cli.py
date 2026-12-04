"""Verify the public JSON contract, including abstention and tied designs."""
import io
import json
import sys

import pytest

from alignment_and_invention_kit.cli import main


@pytest.mark.parametrize(("arguments", "field", "expected"), [
    ("quota 3 .4 .5 .16 --inside-loss .75 --outside-loss .75", "mean_wide", 0),
    ("calibration 0", "excess_loss", 1 / 6),
    ("calibration .4", "excess_loss", 1 / 150),
    ("reference 4 1 .19", "threshold", .2),
    ("deployment 4 2 1", "joint_risk", 3 / 8),
    ("threshold 6 .9 .35 7 9 --ordered", "ordered_risk", .543263765625),
])
def test_numeric_commands(arguments, field, expected, capsys):
    assert main(arguments.split()) == 0
    assert json.loads(capsys.readouterr().out)[field] == pytest.approx(expected)


def test_tie_exposes_two_designs(capsys):
    main("reference 4 1 .2".split())
    data = json.loads(capsys.readouterr().out)
    assert data["low"]["gold_per_check"] == 0
    assert data["high"]["gold_per_check"] == pytest.approx(.4)


def test_retrieve_file_and_stdin(tmp_path, monkeypatch, capsys):
    request = {"owners": ["A", "B"], "name_matches": [True, False], "alpha": 0}
    content = json.dumps(request)
    path = tmp_path / "request.json"
    path.write_text(content, encoding="utf-8-sig")
    main(["retrieve", str(path)])
    expected = json.loads(capsys.readouterr().out)
    assert expected["probabilities"] == {"A": 1, "B": 0}
    assert expected["log_probabilities"]["B"] is None
    monkeypatch.setattr(sys, "stdin", io.StringIO(content))
    main(["retrieve", "-"])
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.parametrize("arguments", [
    "quota 3 .2 .3 .4 --outside-high .1", "calibration -.1",
    "reference 4 1 1 --contract sparse --beta 2", "threshold 1 .5 .2 -1 1",
])
def test_cli_rejects_bad_models(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        main(arguments.split())
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
