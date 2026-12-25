"""Tests for logging backends (JSONL, CSV, Console, NoOp, Collection, W&B, TensorBoard)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import dax


def test_local_console_noop_and_collection_loggers(tmp_path: Path) -> None:
    buf = io.StringIO()
    jsonl = dax.JSONLLogger(tmp_path / "jsonl")
    csv_log = dax.CSVLogger(tmp_path / "csv")
    console = dax.ConsoleLogger(stream=buf, prefix="run1")
    noop = dax.NoOpLogger()
    coll = dax.LoggerCollection([jsonl, csv_log, console, noop])

    coll.log_hyperparams({"lr": 1e-3, "batch_size": 32})
    coll.log_metrics({"train/loss": 1.5}, step=1)
    coll.log_metrics({"train/loss": 0.9, "val/loss": 1.1}, step=2)
    coll.log_histogram(
        "grad_hist/l1",
        dax.HistogramData(counts=np.array([1, 3, 2]), bin_edges=np.array([0.0, 1.0, 2.0, 3.0])),
        step=2,
    )
    coll.finalize()

    lines = [
        json.loads(line) for line in (tmp_path / "jsonl" / "metrics.jsonl").read_text().splitlines()
    ]
    assert len(lines) == 3
    assert lines[0]["train/loss"] == 1.5
    assert lines[2]["histogram"] == "grad_hist/l1"
    assert json.loads((tmp_path / "jsonl" / "hparams.json").read_text())["lr"] == 1e-3

    with (tmp_path / "csv" / "metrics.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert "val/loss" in rows[1]
    assert "[run1] step=1" in buf.getvalue()


def test_wandb_logger_mocked_features(tmp_path: Path) -> None:
    mock_wandb = MagicMock()
    mock_run = MagicMock()
    mock_wandb.init.return_value = mock_run
    mock_artifact = MagicMock()
    mock_wandb.Artifact.return_value = mock_artifact
    art_file = tmp_path / "model.txt"
    art_file.write_text("weights", encoding="utf-8")

    with patch.dict("sys.modules", {"wandb": mock_wandb}):
        logger = dax.WandbLogger(
            project="dax-test",
            name="exp-1",
            group="ablations",
            tags=["jax", "test"],
            mode="offline",
            base_url="https://custom-wandb.example.com",
            save_dir=tmp_path,
        )
        logger.define_metric("val/*", step_metric="global_step", summary="min")
        logger.log_hyperparams({"lr": 3e-4})
        logger.log_metrics({"train/loss": 0.5}, step=10)
        logger.log_histogram(
            "grad/l1",
            dax.HistogramData(counts=np.array([2, 4]), bin_edges=np.array([0.0, 0.5, 1.0])),
            step=10,
        )
        logger.log_media(
            "img", dax.ImageData(np.zeros((8, 8, 3), dtype=np.uint8), caption="s"), step=10
        )
        logger.log_media("tbl", dax.TableData(columns=["a", "b"], rows=[[1, 2]]), step=10)
        logger.log_artifact(art_file, name="ckpt", artifact_type="model", aliases=["best"])
        logger.finalize()

    mock_wandb.Settings.assert_called_once_with(base_url="https://custom-wandb.example.com")
    mock_wandb.init.assert_called_once()
    mock_run.define_metric.assert_called_once_with(
        "val/*", step_metric="global_step", summary="min"
    )
    mock_run.config.update.assert_called_once()
    mock_wandb.Histogram.assert_called_once()
    mock_wandb.Image.assert_called_once()
    mock_wandb.Table.assert_called_once()
    mock_artifact.add_file.assert_called_once_with(str(art_file.resolve()))
    mock_run.log_artifact.assert_called_once()
    mock_run.finish.assert_called_once()


def test_tensorboard_logger_writes_events(tmp_path: Path) -> None:
    tb = dax.TensorBoardLogger(tmp_path / "tb", name="run1")
    tb.log_hyperparams({"lr": 1e-3})
    tb.log_metrics({"loss": 0.5}, step=1)
    tb.log_histogram(
        "g",
        dax.HistogramData(counts=np.array([1, 2, 1]), bin_edges=np.array([0.0, 1.0, 2.0, 3.0])),
        step=1,
    )
    tb.log_media("notes", dax.TableData(columns=["k", "v"], rows=[["a", 1]]), step=1)
    tb.finalize()
    event_files = list((tmp_path / "tb" / "run1").glob("events.out.tfevents.*"))
    assert event_files
