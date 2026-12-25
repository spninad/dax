"""Weights & Biases logger supporting custom endpoints (base_url) and offline mode."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dax.loggers.base import HistogramData, ImageData, Logger, TableData, VideoData


def _import_wandb() -> Any:
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "WandbLogger requires the optional 'wandb' dependency. "
            "Install with: uv add 'dax[wandb]' (or pip install 'dax[wandb]')."
        ) from exc
    return wandb


class WandbLogger(Logger):
    """Experiment tracking backend backed by Weights & Biases (or compatible endpoints)."""

    def __init__(
        self,
        *,
        project: str | None = None,
        name: str | None = None,
        id: str | None = None,
        entity: str | None = None,
        group: str | None = None,
        tags: Sequence[str] | None = None,
        notes: str | None = None,
        mode: str | None = None,
        resume: bool | str | None = None,
        base_url: str | None = None,
        save_dir: str | Path | None = None,
        config: Mapping[str, Any] | None = None,
        log_model: bool = False,
        settings: Any = None,
    ) -> None:
        self.project = project
        self.name = name
        self.id = id
        self.entity = entity
        self.group = group
        self.tags = list(tags) if tags is not None else None
        self.notes = notes
        self.mode = mode
        self.resume = resume
        self.base_url = base_url
        self.save_dir = str(Path(save_dir).resolve()) if save_dir is not None else None
        self.initial_config = dict(config) if config is not None else None
        self.log_model = log_model
        self._settings = settings
        self._wandb: Any = None
        self._run: Any = None

    @property
    def run(self) -> Any:
        if self._run is None:
            wandb = _import_wandb()
            self._wandb = wandb
            settings_obj = self._settings
            if self.base_url is not None:
                if settings_obj is None:
                    settings_obj = wandb.Settings(base_url=self.base_url)
                elif isinstance(settings_obj, Mapping):
                    merged = dict(settings_obj)
                    merged["base_url"] = self.base_url
                    settings_obj = wandb.Settings(**merged)
            init_kwargs: dict[str, Any] = {}
            for key, val in (
                ("project", self.project),
                ("name", self.name),
                ("id", self.id),
                ("entity", self.entity),
                ("group", self.group),
                ("tags", self.tags),
                ("notes", self.notes),
                ("mode", self.mode),
                ("resume", self.resume),
                ("dir", self.save_dir),
                ("config", self.initial_config),
                ("settings", settings_obj),
            ):
                if val is not None:
                    init_kwargs[key] = val
            self._run = wandb.init(**init_kwargs)
        return self._run

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        if not metrics:
            return
        self.run.log({k: float(v) for k, v in metrics.items()}, step=int(step))

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        self.run.config.update(dict(params), allow_val_change=True)

    def log_histogram(self, name: str, data: HistogramData | Any, step: int) -> None:
        r = self.run
        wandb = self._wandb
        if isinstance(data, HistogramData):
            hist = wandb.Histogram(
                np_histogram=(np.asarray(data.counts), np.asarray(data.bin_edges))
            )
        else:
            hist = wandb.Histogram(np.asarray(data))
        r.log({name: hist}, step=int(step))

    def log_media(self, name: str, media: ImageData | VideoData | TableData, step: int) -> None:
        r = self.run
        wandb = self._wandb
        if isinstance(media, ImageData):
            payload = wandb.Image(media.data, caption=media.caption)
        elif isinstance(media, VideoData):
            payload = wandb.Video(media.data, fps=media.fps, caption=media.caption)
        elif isinstance(media, TableData):
            payload = wandb.Table(
                columns=list(media.columns), data=[list(row) for row in media.rows]
            )
        else:
            raise TypeError(f"Unsupported media type: {type(media).__name__}")
        r.log({name: payload}, step=int(step))

    def log_artifact(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        artifact_type: str = "model",
        aliases: Sequence[str] | None = None,
    ) -> None:
        r = self.run
        wandb = self._wandb
        p = Path(path).resolve()
        art = wandb.Artifact(name=name or p.name, type=artifact_type)
        if p.is_dir():
            art.add_dir(str(p))
        else:
            art.add_file(str(p))
        r.log_artifact(art, aliases=list(aliases) if aliases is not None else None)

    def define_metric(
        self,
        name: str,
        *,
        step_metric: str | None = None,
        summary: str | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if step_metric is not None:
            kwargs["step_metric"] = step_metric
        if summary is not None:
            kwargs["summary"] = summary
        self.run.define_metric(name, **kwargs)

    def finalize(self, status: str = "success") -> None:
        del status
        if self._run is not None:
            self._run.finish()
            self._run = None
