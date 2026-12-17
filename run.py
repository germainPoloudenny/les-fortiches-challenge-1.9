"""Run a TEM-view command or validate a case manifest and predictions."""
from pathlib import Path
import runpy
import subprocess
import sys

COMMANDS = {
    "evidence": "src.benchmark.evidence",
    "sign_check": "src.benchmark.sign_check",
    "origin": "src.benchmark.origin",
    "sensitivity": "src.benchmark.sensitivity",
    "app": "src.web.server",
    "joint_diffraction": "src.pipelines.joint_diffraction",
    "geometry_benchmark": "src.benchmark.geometry",
    "diffraction": "src.diffraction.spots",
    "tem_replay": "src.diffraction.tem_replay",
    "combined": "src.pipelines.combined",
    "refine_ctf": "src.pipelines.refine_ctf",
    "benchmark": "src.benchmark.synthetic",
    "ctf_replay": "src.benchmark.ctf_replay",
    "evaluate_ctf": "src.benchmark.evaluate_ctf",
    "rotation_benchmark": "src.benchmark.rotation_benchmark",
}


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "exit_wave":
        script = Path(__file__).parent / "src/ctf/exit_wave.mjs"
        raise SystemExit(subprocess.call(["node", str(script), *sys.argv[2:]]))
    if command in COMMANDS:
        sys.argv.pop(1)
        module = COMMANDS[command]
    else:
        if command in ("-h", "--help"):
            print("Commands:", *COMMANDS, "exit_wave")
        module = "src.pipelines.files"
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
