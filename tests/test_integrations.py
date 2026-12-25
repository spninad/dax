"""Tests for Hydra, Fiddle, provenance, model_summary, and SimpleProfiler."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import fiddle as fdl
import hydra
import jax
import jax.numpy as jnp
import optax
from flax import nnx
from omegaconf import OmegaConf

import dax
from dax.integrations import (
    fiddle_config_to_dict,
    log_fiddle_config,
    log_hydra_config,
    resolve_hydra_config,
)


class _CfgModel(dax.Module):
    def __init__(self, hidden: int = 8, lr: float = 1e-2, seed: int = 0) -> None:
        rngs = nnx.Rngs(params=seed)
        self.l1 = nnx.Linear(4, hidden, rngs=rngs)
        self.l2 = nnx.Linear(hidden, 2, rngs=rngs)
        self.lr = lr

    def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
        del batch_idx
        x, y = batch
        return jnp.mean((self.l2(jax.nn.relu(self.l1(x))) - y) ** 2)

    def configure_optimizers(self) -> optax.GradientTransformation:
        return optax.adam(self.lr)


def test_hydra_end_to_end(regression_data: Any, tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    train_batches, _ = regression_data
    cfg_dir = tmp_path / "conf"
    cfg_dir.mkdir()
    (cfg_dir / "config.yaml").write_text(
        """
model:
  _target_: tests.test_integrations._CfgModel
  hidden: 8
  lr: 0.02
trainer:
  _target_: dax.Trainer
  max_steps: 4
  enable_checkpointing: false
  logger:
    _target_: dax.JSONLLogger
    save_dir: ${log_dir}
log_dir: /tmp/placeholder
""".lstrip(),
        encoding="utf-8",
    )
    with hydra.initialize_config_dir(config_dir=str(cfg_dir.resolve()), version_base=None):
        cfg = hydra.compose(
            config_name="config",
            overrides=[f"log_dir={tmp_path / 'hydra_logs'}", "model.hidden=12"],
        )
    resolved = resolve_hydra_config(cfg)
    assert resolved["model"]["hidden"] == 12
    model = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.trainer)
    log_hydra_config(trainer.logger, cfg)
    trainer.fit(model, train_batches)
    trainer.finalize()
    assert (tmp_path / "hydra_logs" / "hparams.json").exists()
    assert OmegaConf.is_dict(cfg)


def test_fiddle_end_to_end(regression_data: Any, tmp_path: Path) -> None:
    train_batches, _ = regression_data
    model_cfg = fdl.Config(_CfgModel, hidden=8, lr=0.01)
    logger_cfg = fdl.Config(dax.JSONLLogger, save_dir=str(tmp_path / "fiddle_logs"))
    trainer_cfg = fdl.Config(
        dax.Trainer,
        max_steps=4,
        enable_checkpointing=False,
        logger=logger_cfg,
    )
    # Apply override just like a research experiment sweep.
    model_cfg.hidden = 16
    model_cfg.lr = 0.03

    as_dict = fiddle_config_to_dict({"model": model_cfg, "trainer": trainer_cfg})
    assert as_dict["model"]["hidden"] == 16

    model = fdl.build(model_cfg)
    trainer = fdl.build(trainer_cfg)
    log_fiddle_config(trainer.logger, model_cfg)
    trainer.fit(model, train_batches)
    trainer.finalize()
    assert (tmp_path / "fiddle_logs" / "hparams.json").exists()


def test_provenance_summary_and_profiler() -> None:
    mod = _CfgModel(hidden=8)
    s = dax.model_summary(mod)
    assert s.trainable_params == (4 * 8 + 8) + (8 * 2 + 2)
    assert "Total" in s.format()

    prov = dax.capture_provenance(config={"lr": 1e-3}, seed=7, dataset_info={"name": "synth"})
    assert prov["seed"] == 7
    assert prov["packages"]["jax"] is not None
    assert prov["dataset"]["name"] == "synth"

    prof = dax.SimpleProfiler()
    with prof.profile("step"):
        _ = sum(range(100))
    summary = prof.summary()
    assert summary["step"]["count"] == 1.0
    assert "step" in prof.format_summary()
