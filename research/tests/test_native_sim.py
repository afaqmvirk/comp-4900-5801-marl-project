"""Compile and run the simulator against an independent causal-route oracle."""

from pathlib import Path
import os
import subprocess


def test_native_simulator(tmp_path):
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / ("native_cases.exe" if os.name == "nt" else "native_cases")
    subprocess.run(
        [
            os.environ.get("CXX", "g++"), "-std=c++17", "-O2",
            str(root / "tests/native_cases.cpp"), str(root / "native/sim.cpp"),
            "-o", str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)
