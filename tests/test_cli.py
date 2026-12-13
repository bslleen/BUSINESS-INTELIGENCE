"""Phase 0/1: the CLI entry point."""

from pathlib import Path

import pytest

from baggage.cli import PLANNED, main

ROOT = Path(__file__).resolve().parents[1]


def test_help_lists_all_commands(capsys):
    with pytest.raises(SystemExit) as info:
        main(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    for command in ["config", "sample", *PLANNED]:
        assert command in out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage: baggage" in capsys.readouterr().out


def test_config_command(capsys):
    assert main(["config", str(ROOT / "configs" / "scenarios" / "s1_more_agents.yaml")]) == 0
    out = capsys.readouterr().out
    assert "agents: 5" in out
    assert "exp(75)" in out


def test_config_command_reports_errors(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"extends: {ROOT / 'configs' / 'baseline.yaml'}\nramp:\n  agents: 0\n")
    assert main(["config", str(bad)]) == 1
    assert "ramp.agents" in capsys.readouterr().err


def test_sample_command(capsys):
    assert main(["sample", "tri(3,4,6)", "--n", "2000"]) == 0
    out = capsys.readouterr().out
    assert "theory mean  : 4.3333" in out


def test_sample_command_bad_spec(capsys):
    assert main(["sample", "tri(3,4)"]) == 1
    assert "takes 3 argument" in capsys.readouterr().err


@pytest.mark.parametrize("command", list(PLANNED))
def test_planned_commands_say_which_phase(command, capsys):
    assert main([command, "--anything", "x"]) == 2
    assert "Phase" in capsys.readouterr().err
