# Feature Comparison: PyTorch Lightning, Lightning Fabric, and Dax

Honest status matrix reflecting what is implemented and verified in Dax v0.1.0.

| Capability | PyTorch Lightning | Lightning Fabric | Dax v0.1.0 |
|---|---|---|---|
| Managed `fit` / `validate` / `test` / `predict` | Yes | No | Yes (verified on CPU) |
| Custom loop facade | No | Yes | Yes (`dax.Fabric`, verified) |
| Standalone component reuse | Limited | Partial | Yes (Layer 0 modules independent) |
| Multi-optimizer / manual optimization | Yes | Yes | Yes (`optimization_step` + `OptimizerHandle`) |
| Native `jax.jit` + `jax.lax.scan` multi-step execution | `torch.compile` optional | `torch.compile` optional | Yes (`steps_per_execution`, verified) |
| Explicit checkpointable named RNG streams | Manual | Manual | Yes (`RngManager`, verified) |
| Stage-isolated eval RNG | Manual | Manual | Yes (`fork_for_stage`, verified) |
| Multi-policy union checkpoint retention | Separate callback per rule | Manual | Yes (union semantics + stale-metric guard, verified) |
| Async distributed checkpointing | Plugin-based | Plugin-based | Yes (Orbax; tested on 1 & 4 simulated CPU devices) |
| On-device gradient/param/update monitoring & histograms | External (`wandb.watch`) | Manual | Yes (pure-JAX on-device stats, zero overhead when inactive) |
| W&B (incl. custom `base_url`), TensorBoard, CSV, JSONL, Console, NoOp | Yes | Yes | Yes (W&B verified via mocks; offline socket blocked in sandbox) |
| Mixed precision & dynamic FP16 loss scaling | Yes | Yes | Yes (`32/64/bf16/fp16` true & mixed, pure-JAX `LossScaler`) |
| Data parallelism & N-D tensor/model sharding | DDP/FSDP/DeepSpeed | DDP/FSDP/DeepSpeed | Yes (`Mesh`/`NamedSharding`; tested on 4 simulated CPU devices) |
| Hydra & Fiddle interoperability | Hydra common | Manual | Yes (optional extras + verified E2E tests) |
| Built-in LR finder / batch size tuner | Yes | No | Not yet implemented |
| Multi-node launcher (SLURM/MPI/Kubernetes) | Yes | Yes | Relies on `jax.distributed.initialize()` externally |
| Physical multi-GPU/TPU & multi-host verification | Yes | Yes | Untested locally (simulated CPU devices only) |
| TensorBoard image logging without Pillow | Depends on Pillow | Depends on Pillow | Requires optional `Pillow` |
| Automatic `wandb` checkpoint artifact upload hook | `log_model` supported | Manual | Helper `log_artifact()` exists; automatic callback upload not wired |
