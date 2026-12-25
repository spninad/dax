"""TensorBoard logger backend powered by optional tensorboardX."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from dax.loggers.base import HistogramData, ImageData, Logger, TableData, VideoData


def _import_writer() -> Any:
    try:
        from tensorboardX import SummaryWriter
    except ImportError as exc:
        raise ImportError(
            "TensorBoardLogger requires the optional 'tensorboard' dependency. "
            "Install with: uv add 'dax[tensorboard]'."
        ) from exc
    return SummaryWriter


class TensorBoardLogger(Logger):
    """Experiment tracking backend writing TensorBoard event files via tensorboardX."""

    def __init__(
        self,
        log_dir: str | Path,
        *,
        name: str | None = None,
        flush_secs: int = 30,
    ) -> None:
        root = Path(log_dir).resolve()
        self.log_dir = root / name if name is not None else root
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.flush_secs = int(flush_secs)
        self._writer: Any = None

    @property
    def writer(self) -> Any:
        if self._writer is None:
            SummaryWriter = _import_writer()
            self._writer = SummaryWriter(logdir=str(self.log_dir), flush_secs=self.flush_secs)
        return self._writer

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        w = self.writer
        for k, v in metrics.items():
            w.add_scalar(k, float(v), global_step=int(step))

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        flat = {
            k: v if isinstance(v, (int, float, str, bool)) else str(v) for k, v in params.items()
        }
        self.writer.add_hparams(flat, {})

    def log_histogram(self, name: str, data: HistogramData | Any, step: int) -> None:
        w = self.writer
        if isinstance(data, HistogramData):
            counts = np.asarray(data.counts, dtype=np.float64)
            edges = np.asarray(data.bin_edges, dtype=np.float64)
            min_v = float(edges[0]) if edges.size else 0.0
            max_v = float(edges[-1]) if edges.size else 0.0
            num = float(np.sum(counts))
            centers = 0.5 * (edges[:-1] + edges[1:]) if edges.size > 1 else np.zeros_like(counts)
            total = float(np.sum(counts * centers))
            sq_total = float(np.sum(counts * centers * centers))
            w.add_histogram_raw(
                name,
                min=min_v,
                max=max_v,
                num=num,
                sum=total,
                sum_squares=sq_total,
                bucket_limits=edges[1:],
                bucket_counts=counts,
                global_step=int(step),
            )
        else:
            w.add_histogram(name, np.asarray(data), global_step=int(step))

    def log_media(self, name: str, media: ImageData | VideoData | TableData, step: int) -> None:
        w = self.writer
        if isinstance(media, ImageData):
            w.add_image(name, np.asarray(media.data), global_step=int(step))
        elif isinstance(media, TableData):
            lines = [" | ".join(media.columns), " | ".join("---" for _ in media.columns)]
            for row in media.rows:
                lines.append(" | ".join(str(x) for x in row))
            w.add_text(name, "\n".join(lines), global_step=int(step))

    def flush(self) -> None:
        if self._writer is not None:
            self._writer.flush()

    def finalize(self, status: str = "success") -> None:
        del status
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None
