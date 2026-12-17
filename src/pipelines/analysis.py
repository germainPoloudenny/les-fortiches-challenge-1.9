"""Recompute both parts from the public kit and simulator, without saved answers."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from src.diffraction.tem_replay import generate
from src.pipelines.combined import combine
from src.pipelines.comparison import finalize, export_uncertainties
from src.pipelines.joint_diffraction import predict
from src.pipelines.refine_ctf import refine


def cases_path(kit: Path) -> Path:
    return kit / "challenges/03-analysis-ground-truth/data/cases.csv"


def missing(kit: Path, simulator: Path) -> list[str]:
    requirements = {
        "challenge data": cases_path(kit),
        "starter kit": kit / "kit/temview_kit/__init__.py",
        "TEM-view": simulator / "js/sim.js",
    }
    absent = [key for key, file in requirements.items() if not file.is_file()]
    if not shutil.which("node"):
        absent.append("Node.js")
    return absent


def analyze(kit: Path, simulator: Path, output: Path) -> Path:
    absent = missing(kit, simulator)
    if absent:
        raise ValueError("Missing " + ", ".join(absent))
    cases = cases_path(kit)
    output.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(dir=output, prefix="analysis-"))
    sys.path.insert(0, str((kit / "kit").resolve()))
    os.environ["TEMVIEW_ROOT"] = str(simulator.resolve())
    import temview_kit

    bank, grid = job / "bank", job / "grid.jsonl"
    part_b, baseline = job / "diffraction.csv", job / "baseline.csv"
    comparisons = job / "comparisons"
    comparisons.mkdir()
    generate(bank)
    predict(cases, None, bank, part_b, recenter=True, comparisons=comparisons)
    tem = temview_kit.connect()
    try:
        combine(cases, part_b, baseline, tem)
    finally:
        tem.close()
    with grid.open("xb") as stream:
        subprocess.run(
            ["node", "src/ctf/exit_wave.mjs", "--grid"], stdout=stream, check=True
        )
    result = job / "predictions.csv"
    refine(
        cases,
        baseline,
        grid,
        result,
        align=True,
        background=True,
        comparisons=comparisons,
    )
    finalize(comparisons, result, cases)
    export_uncertainties(comparisons, result, cases)
    return result
