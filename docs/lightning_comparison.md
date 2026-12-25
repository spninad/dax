# Feature Comparison: PyTorch Lightning, Lightning Fabric, and Dax

Initial design matrix; updated with verified implementation status as phases complete.

| Capability | PyTorch Lightning | Lightning Fabric | Dax |
|---|---|---|---|
| Managed `fit` / `validate` / `test` / `predict` | Yes | No | Planned (P0) |
| Custom loop infrastructure | No | Yes | Planned (P0, `dax.Fabric`) |
| Standalone component use | Limited | Partial | Planned (P0, Layer 0) |
| Multi-optimizer / manual optimization | Yes | Yes | Planned (P1, `optimization_step`) |
| Pure JIT-compatible compiled steps | `torch.compile` optional | `torch.compile` optional | Planned (P0, native `jax.jit` + `lax.scan`) |
| Explicit checkpointable named RNG streams | Manual | Manual | Planned (P0, `RngManager`) |
| Eval RNG isolation | Manual | Manual | Planned (P0) |
| Multi-policy union checkpoint retention | Single `ModelCheckpoint` per rule | Manual | Planned (P0, `CheckpointManager` + policies) |
| Async distributed checkpointing | Plugin-based | Plugin-based | Planned (P0, Orbax) |
| On-device gradient/param monitoring & histograms | External (`wandb.watch`) | Manual | Planned (P1, JAX-native) |
| W&B, TensorBoard, CSV, JSONL, Console, NoOp | Yes | Yes | Planned (P0/P1) |
| Mixed precision & dynamic loss scaling | Yes | Yes | Planned (P0/P2) |
| Data parallelism & model sharding | DDP/FSDP/DeepSpeed | DDP/FSDP/DeepSpeed | Planned (P0/P2, `Mesh`/`NamedSharding`) |
| Hydra & Fiddle interoperability | Hydra common | Manual | Planned (P1) |
