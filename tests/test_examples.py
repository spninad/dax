"""Smoke tests ensuring all 10 runnable examples execute cleanly on CPU."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"

EXAMPLE_SCRIPTS = [
    "01_minimal_regression.py",
    "02_classification_checkpointing.py",
    "03_fabric_custom_loop.py",
    "04_custom_optimization_actor_critic.py",
    "05_wandb_and_gradient_monitoring.py",
    "06_checkpoint_restoration.py",
    "07_hydra_experiment/run.py",
    "08_fiddle_experiment.py",
    "09_multi_device_training.py",
    "10_flow_matching.py",
]


@pytest.mark.parametrize("rel_path", EXAMPLE_SCRIPTS)
def test_example_runs(rel_path: str) -> None:
    env = os.environ.copy()
    env["DAX_EXAMPLE_NO_WANDB"] = "1"
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES_DIR / rel_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Example {rel_path} failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
