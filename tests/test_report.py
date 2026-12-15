"""The report: numbers come from the result files, and the build stops when it should."""

import re
import shutil
from pathlib import Path

import pytest

from baggage.config import load_config
from baggage.experiment import BASELINE_PATH, PROJECT_ROOT, SCENARIOS_DIR
from baggage.pipeline import run_args, video_steps
from baggage.report import CLAIMS, NBSP, REPORT_DIR, Builder, ReportError, french, load_builder, read_tables

FINDINGS = """
R = 40 replications per scenario.

### 1. Agents

- Last bag on the belt: **-0.89 min** (95 % CI -0.97 min to -0.82 min); others **+0.11 min** (95 % CI +0.08 min to +0.14 min).

| agents | mean |
|---|---|
| 2 | 4.64 ± 0.18 |
"""


@pytest.fixture
def builder() -> Builder:
    configs = {"baseline": load_config(BASELINE_PATH), **{p.stem: load_config(p) for p in SCENARIOS_DIR.glob("*.yaml")}}
    return Builder({"findings": FINDINGS}, configs)


@pytest.mark.parametrize("english, expected", [
    ("3.71 ± 0.15", "3,71 ± 0,15"), ("-0.44 min", f"−0,44{NBSP}min"), ("+10.20 pax", f"+10,20{NBSP}passagers"),
    ("1009900", f"1{NBSP}009{NBSP}900"), ("tri(5, 8)", "tri(5, 8)"), ("s1 - s0", "s1 - s0")])
def test_french_numbers(english, expected):
    assert french(english) == expected


def test_lookups(builder):
    assert builder.find("findings", r"(\d+) replications per scenario") == "40"
    assert builder.cell("findings", "agents", "2", "mean") == "4,64 ± 0,18"
    assert builder.diff("1", "Last bag") == french("-0.89 min (IC à 95 % : -0.97 à -0.82)")
    assert builder.diff2("1", "Last bag").startswith("+0,11")
    assert builder.gain("1", "Last bag") == f"0,89{NBSP}min"
    assert builder.param("ramp.agents") == "3"
    assert builder.param("s1_more_agents ramp.agents") == "5"


@pytest.mark.parametrize("directive", [
    "find findings | nothing like (this)", "cell findings | agents | 9 | mean", "diff 1 | no such line", "diff 7 | Last bag",
    "ref f:none", "typo x", "figure f:x | no_such_file.png | 50% | Caption"])
def test_unknown_reference_stops_the_build(builder, directive):
    with pytest.raises(ReportError):
        builder._directive(directive)


def test_changed_conclusion_stops_the_build(builder):
    with pytest.raises(ReportError, match="conclusions changed"):
        builder.build("text")
    assert CLAIMS


def test_no_result_is_typed_by_hand():
    """Outside the directives, the template holds no decimal number other than method constants."""
    text = (REPORT_DIR / "rapport.template.md").read_text(encoding="utf-8")
    body = text.split("---\n", 2)[2]
    body = re.sub(r"\{\{.+?\}\}(?!\})|\$\$.+?\$\$|\$[^$\n]+\$|<http[^>]+>", "", body, flags=re.S)
    assert set(re.findall(r"\d+[,.]\d+", body)) <= {"0,01"}                      # threshold of the second-level test
    assert not re.findall(r"\d+ ?(?:min)\b", body.replace("plus de 10 min", ""))


def test_every_figure_and_table_is_referenced_once_and_exists():
    text = (REPORT_DIR / "rapport.template.md").read_text(encoding="utf-8")
    figures = re.findall(r"\{\{figure ([\w:]+) \| (\S+)", text)
    assert len({k for k, _ in figures}) == len(figures) > 20
    for key, file in figures:
        assert (REPORT_DIR / "figures" / file).is_file(), file
        assert f"{{{{ref {key}}}}}" in text, f"figure {key} is never mentioned"


def test_videos_use_the_scenario_files():
    assert run_args("baseline", 1) == ["run", "--config", "configs/baseline.yaml", "--seed", "1"]
    assert (PROJECT_ROOT / run_args("s4_two_flights_same_belt", 1)[2]).is_file()


# ---- with the real results (after `baggage all`)

results = pytest.mark.skipif(not (PROJECT_ROOT / "outputs/rngtest/rngtest.md").is_file()
                             or not (PROJECT_ROOT / "outputs/compare/findings.md").is_file(), reason="run `baggage all` first")


@results
def test_full_report(tmp_path):
    pytest.importorskip("typst")
    pytest.importorskip("pypandoc")
    from docx import Document

    from baggage.report import write_report

    shutil.copytree(REPORT_DIR / "figures", tmp_path / "figures")
    md, pdf, docx = write_report(PROJECT_ROOT / "outputs", tmp_path)
    text = md.read_text(encoding="utf-8")
    assert not re.search(r"\{\{(find|cell|diff|gain|param|table|figure|ref)\b", text)
    assert pdf.read_bytes()[:5] == b"%PDF-" and pdf.stat().st_size > 500_000
    doc = Document(str(docx))
    assert len(doc.inline_shapes) == len(re.findall(r"^!\[", text, flags=re.M))
    assert len(doc.tables) == len([t for t in read_tables(text)])
    width = doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin
    assert all(s.width <= width for s in doc.inline_shapes)
    xml = doc.part.blob.decode("utf-8")
    assert xml.index('fldCharType="separate"') < xml.index('w:anchor="bibliographie"') < xml.index('fldCharType="end"')
    assert "w:dirty" not in xml                                      # Word would ask a question on opening


@results
def test_readme_findings_match_the_results():
    b = load_builder(PROJECT_ROOT / "outputs")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8").split("## Findings")[1].split("## Install")[0]
    for finding, text in (("1", "shortens the mean carousel wait"), ("2", "Unloading priority bags first"), ("3", "First bag"),
                          ("3", "Last bag"), ("4", "Carousel wait:"), ("4", "Total time:"), ("6", "One more loader (s9)")):
        value = b.gain(finding, text).split(NBSP)[0].replace(",", ".")
        assert f"{value} min" in readme, (finding, text, value)
    gap = b.find("findings", r"two flights land (\d+) min apart or less")
    assert f"{gap} min apart or less" in readme


@results
def test_video_steps_export_three_videos(monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    videos = [s for s in video_steps() if s[0] == "video"]
    assert [Path(v[v.index("--out") + 1]).name for v in videos] == ["demo_baseline.mp4", "compare_s4_s5.mp4", "compare_s0_s6.mp4"]
