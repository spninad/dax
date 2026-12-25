"""Monitoring callbacks: GradientMonitor, ParameterMonitor, and LearningRateMonitor."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import jax
from flax import nnx

from dax.callbacks.base import Callback
from dax.loggers.base import Logger
from dax.module import extract_lr_from_opt_state
from dax.monitoring import (
    StatsConfig,
    compute_tree_stats,
    compute_update_ratio_stats,
    emit_stats,
)


class GradientMonitor(Callback):
    """On-device gradient and optimizer-update monitoring callback.

    Works seamlessly inside ``Trainer`` (compiled directly into separate
    monitoring step variants so non-monitored steps incur zero overhead) and
    standalone via ``log_step()`` inside custom ``Fabric``/JAX loops.
    """

    priority = 30
    _is_dax_grad_monitor = True

    def __init__(
        self,
        *,
        every_n_steps: int = 100,
        global_norm: bool = True,
        layer_norms: bool = True,
        histograms: bool = False,
        histogram_every_n_steps: int = 1000,
        histogram_bins: int = 64,
        mean_std: bool = False,
        extrema: bool = False,
        nonfinite: bool = True,
        update_norms: bool = True,
        update_to_param_ratio: bool = True,
        pre_and_post_clip: bool = True,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        granularity: Literal["layer", "param"] = "layer",
    ) -> None:
        self.every_n_steps = max(1, int(every_n_steps))
        self.histogram_every_n_steps = max(1, int(histogram_every_n_steps))
        self.config = StatsConfig(
            global_norm=global_norm,
            layer_norms=layer_norms,
            histograms=histograms,
            histogram_bins=int(histogram_bins),
            mean_std=mean_std,
            extrema=extrema,
            nonfinite=nonfinite,
            update_norms=update_norms,
            update_to_param_ratio=update_to_param_ratio,
            pre_and_post_clip=pre_and_post_clip,
            include=tuple(include) if include is not None else None,
            exclude=tuple(exclude) if exclude is not None else None,
            granularity=granularity,
        )

    def should_run(self, step: int) -> bool:
        return step > 0 and (
            step % self.every_n_steps == 0
            or (self.config.histograms and step % self.histogram_every_n_steps == 0)
        )

    def should_run_histograms(self, step: int) -> bool:
        return bool(
            self.config.histograms and step > 0 and step % self.histogram_every_n_steps == 0
        )

    def make_monitor_fn(self, *, include_histograms: bool = False):
        cfg = self.config

        def _fn(raw_grads: Any, clipped_grads: Any, updates: Any, params: Any) -> dict[str, Any]:
            pre_stats = compute_tree_stats(
                raw_grads, cfg, prefix="grad", include_histograms=include_histograms
            )
            scalars: dict[str, jax.Array] = dict(pre_stats["scalars"])
            histograms: dict[str, tuple[jax.Array, jax.Array]] = dict(pre_stats["histograms"])
            if cfg.pre_and_post_clip:
                post_cfg = StatsConfig(
                    global_norm=cfg.global_norm,
                    layer_norms=False,
                    histograms=False,
                    mean_std=False,
                    extrema=False,
                    nonfinite=False,
                    update_norms=False,
                    update_to_param_ratio=False,
                    pre_and_post_clip=False,
                    include=cfg.include,
                    exclude=cfg.exclude,
                    granularity=cfg.granularity,
                )
                post_stats = compute_tree_stats(
                    clipped_grads, post_cfg, prefix="grad_clipped", include_histograms=False
                )
                scalars.update(post_stats["scalars"])
            if cfg.update_norms or cfg.update_to_param_ratio:
                scalars.update(compute_update_ratio_stats(updates, params, cfg))
            return {"scalars": scalars, "histograms": histograms}

        return _fn

    def emit(self, logger: Logger, stats_bundle: dict[str, Any], *, step: int) -> None:
        emit_stats(logger, stats_bundle, step=step)

    def log_step(
        self,
        logger: Logger,
        step: int,
        grads: Any,
        *,
        clipped_grads: Any | None = None,
        updates: Any | None = None,
        params: Any | None = None,
    ) -> dict[str, Any] | None:
        """Standalone helper for custom training loops."""
        if not self.should_run(step):
            return None
        want_hist = self.should_run_histograms(step)
        fn = self.make_monitor_fn(include_histograms=want_hist)
        c_grads = grads if clipped_grads is None else clipped_grads
        u = grads if updates is None else updates
        p = grads if params is None else params
        bundle = fn(grads, c_grads, u, p)
        emit_stats(logger, bundle, step=step)
        return bundle


class ParameterMonitor(Callback):
    """On-device parameter (and optional activation) monitoring callback."""

    priority = 35

    def __init__(
        self,
        *,
        every_n_steps: int = 500,
        layer_norms: bool = True,
        histograms: bool = False,
        histogram_every_n_steps: int = 1000,
        histogram_bins: int = 64,
        mean_std: bool = True,
        extrema: bool = True,
        nonfinite: bool = True,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        granularity: Literal["layer", "param"] = "layer",
        log_activations: bool = False,
    ) -> None:
        self.every_n_steps = max(1, int(every_n_steps))
        self.histogram_every_n_steps = max(1, int(histogram_every_n_steps))
        self.log_activations = bool(log_activations)
        self.config = StatsConfig(
            global_norm=True,
            layer_norms=layer_norms,
            histograms=histograms,
            histogram_bins=int(histogram_bins),
            mean_std=mean_std,
            extrema=extrema,
            nonfinite=nonfinite,
            update_norms=False,
            update_to_param_ratio=False,
            pre_and_post_clip=False,
            include=tuple(include) if include is not None else None,
            exclude=tuple(exclude) if exclude is not None else None,
            granularity=granularity,
        )
        self._jit_fn: Any = None
        self._jit_hist_fn: Any = None

    def _get_fn(self, *, include_hist: bool):
        if include_hist:
            if self._jit_hist_fn is None:
                self._jit_hist_fn = jax.jit(
                    lambda p: compute_tree_stats(
                        p, self.config, prefix="param", include_histograms=True
                    )
                )
            return self._jit_hist_fn
        if self._jit_fn is None:
            self._jit_fn = jax.jit(
                lambda p: compute_tree_stats(
                    p, self.config, prefix="param", include_histograms=False
                )
            )
        return self._jit_fn

    def log_params(
        self,
        logger: Logger,
        step: int,
        params: Any,
        *,
        activations: Any | None = None,
    ) -> dict[str, Any]:
        """Standalone helper computing and logging parameter (and optional activation) stats."""
        want_hist = bool(
            self.config.histograms and step > 0 and step % self.histogram_every_n_steps == 0
        )
        bundle = self._get_fn(include_hist=want_hist)(params)
        emit_stats(logger, bundle, step=step)
        if self.log_activations and activations is not None:
            act_bundle = compute_tree_stats(
                activations, self.config, prefix="act", include_histograms=want_hist
            )
            emit_stats(logger, act_bundle, step=step)
        return bundle

    def on_train_batch_end(
        self, runner: Any, module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        del outputs, batch_idx
        if not runner.fabric.is_global_zero:
            return
        step = int(runner.global_step)
        if step <= 0:
            return
        want_hist = bool(self.config.histograms and step % self.histogram_every_n_steps == 0)
        if step % self.every_n_steps != 0 and not want_hist:
            return
        state = getattr(runner, "_state", None)
        params = state.params if state is not None else nnx.state(module, nnx.Param)
        activations = None
        if self.log_activations and state is not None:
            try:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                m = nnx.merge(runner._graphdef, params, state.other_state)
                m.eval()
                if hasattr(nnx, "capture"):
                    _, inter = nnx.capture(m, nnx.Intermediate)(x)
                    activations = inter
            except Exception:
                activations = None
        self.log_params(runner.logger, step, params, activations=activations)


class LearningRateMonitor(Callback):
    """Logs active learning rates from Optax ``InjectHyperparams`` or ``lr_schedule``."""

    priority = 20

    def __init__(
        self,
        *,
        every_n_steps: int = 1,
        logging_interval: Literal["step", "epoch"] = "step",
    ) -> None:
        if logging_interval not in ("step", "epoch"):
            raise ValueError(
                f"logging_interval must be 'step' or 'epoch', got {logging_interval!r}"
            )
        self.every_n_steps = max(1, int(every_n_steps))
        self.logging_interval = logging_interval

    def _emit_lrs(self, runner: Any) -> None:
        if not runner.fabric.is_global_zero:
            return
        state = getattr(runner, "_state", None)
        if state is None:
            return
        step = int(runner.global_step)
        lrs: dict[str, float] = {}
        opt_cfgs = getattr(runner, "_opt_configs", {})
        for name, opt_state in state.opt_states.items():
            lr = extract_lr_from_opt_state(opt_state)
            if lr is None and name in opt_cfgs and opt_cfgs[name].lr_schedule is not None:
                lr = opt_cfgs[name].lr_schedule(step)
            if lr is not None:
                key = "lr" if name == "default" else f"lr/{name}"
                lrs[key] = float(lr)
        if lrs:
            runner.logger.log_metrics(lrs, step=step)

    def on_train_batch_end(
        self, runner: Any, module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        del module, outputs, batch, batch_idx
        step = int(runner.global_step)
        if self.logging_interval == "step" and step > 0 and step % self.every_n_steps == 0:
            self._emit_lrs(runner)

    def on_train_epoch_end(self, runner: Any, module: Any) -> None:
        del module
        if self.logging_interval == "epoch":
            self._emit_lrs(runner)
