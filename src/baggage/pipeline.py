"""``baggage all``: every result of the project, in order, from an empty outputs/ folder."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import time
from pathlib import Path

from .experiment import PROJECT_ROOT

S4, S5, S6 = "s4_two_flights_same_belt", "s5_two_flights_two_belts", "s6_fast_passport"
# scenario A, scenario B, video, length in s
COMPARISONS = [(S4, S5, "compare_s4_s5", 85), ("baseline", S6, "compare_s0_s6", 80)]


def missing_tools() -> list[str]:
    """What has to be installed before a long run can succeed."""
    missing = [f"the Python package '{m}' (pip install -e \".[all]\")"
               for m in ("pygame", "imageio_ffmpeg", "graphviz", "pypandoc", "typst", "docx") if importlib.util.find_spec(m) is None]
    if shutil.which("dot") is None:
        missing.append("Graphviz (brew install graphviz, or apt install graphviz)")
    return missing


def run_args(scenario: str, seed: int) -> list[str]:
    config = "configs/baseline.yaml" if scenario == "baseline" else f"configs/scenarios/{scenario}.yaml"
    return ["run", "--config", config, "--seed", str(seed)]


def video_steps() -> list[list[str]]:
    """The three videos. Each comparison shows the seed closest to the mean difference."""
    from .experiment import representative_seed
    from .findings import load_compare

    runs = load_compare(Path("outputs/compare"))
    steps = [["video", "--trace", "outputs/baseline_seed1.parquet", "--out", "outputs/videos/demo_baseline.mp4"]]
    for a, b, name, seconds in COMPARISONS:
        seed = representative_seed(runs[b], runs[a])["seed"]
        steps += [run_args(a, seed), run_args(b, seed),
                  ["video", "--compare", f"outputs/{a}_seed{seed}.parquet", f"outputs/{b}_seed{seed}.parquet",
                   "--duration", str(seconds), "--out", f"outputs/videos/{name}.mp4"]]
    return steps


def run_all(videos: bool = True) -> int:
    from .cli import main

    missing = missing_tools()
    if missing:
        print("error: install first:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1
    os.chdir(PROJECT_ROOT)                               # every default path starts here
    Path("outputs/videos").mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()

    def run(steps: list[list[str]]) -> int:
        for step in steps:
            print(f"\n=== baggage {' '.join(step)}   [{time.perf_counter() - start:.0f} s]", flush=True)
            code = main(step)
            if code:
                print(f"\nerror: 'baggage {' '.join(step)}' failed (code {code})", file=sys.stderr)
                return code
        return 0

    code = run([*(run_args(s, 1) for s in ("baseline", S4, S5, S6)),
                ["compare"], ["sweep"], ["findings"], ["validate"], ["formal"], ["rngtest"], ["stills"], ["report"]])
    if not code and videos:
        code = run(video_steps())
    if not code:
        print(f"\nDone in {time.perf_counter() - start:.0f} s: tables in outputs/, figures in report/figures/, "
              "report in report/rapport.*" + (", videos in outputs/videos/" if videos else ""))
    return code
