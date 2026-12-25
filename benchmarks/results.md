# Dax Performance Benchmarks

- **Platform**: macOS-27.3-arm64-arm-64bit-Mach-O
- **Python**: 3.13.12
- **JAX**: 0.11.2 (cpu)
- **Devices**: ['cpu:0']

All timings separate step-0 compilation/warmup from steady-state throughput using `jax.block_until_ready`.

## Small MLP

| Configuration | Compile (ms) | Steps/s | Samples/s | ms/step | vs Handwritten |
|---|---:|---:|---:|---:|---:|
| `handwritten_jax` | 86.8 | 19301.4 | 617646 | 0.052 | 1.00x |
| `dax_fabric` | 73.3 | 20906.5 | 669007 | 0.048 | 1.08x |
| `trainer_minimal` | 80.7 | 7539.7 | 241271 | 0.133 | 0.39x |
| `trainer_scan_10` | 91.6 | 3096.7 | 99093 | 0.323 | 0.16x |
| `trainer_jsonl_100` | 68.4 | 7586.7 | 242773 | 0.132 | 0.39x |
| `trainer_grad_monitor` | 71.1 | 681.0 | 21791 | 1.469 | 0.04x |
| `trainer_async_ckpt` | 69.1 | 3262.4 | 104398 | 0.307 | 0.17x |
| `trainer_full_instrumented` | 82.2 | 527.2 | 16871 | 1.897 | 0.03x |

## Medium MLP

| Configuration | Compile (ms) | Steps/s | Samples/s | ms/step | vs Handwritten |
|---|---:|---:|---:|---:|---:|
| `handwritten_jax` | 77.0 | 717.4 | 91831 | 1.394 | 1.00x |
| `dax_fabric` | 68.4 | 647.4 | 82863 | 1.545 | 0.90x |
| `trainer_minimal` | 76.0 | 636.2 | 81430 | 1.572 | 0.89x |
| `trainer_scan_10` | 106.1 | 602.9 | 77167 | 1.659 | 0.84x |
| `trainer_jsonl_100` | 66.5 | 674.5 | 86333 | 1.483 | 0.94x |
| `trainer_grad_monitor` | 71.3 | 328.9 | 42104 | 3.040 | 0.46x |
| `trainer_async_ckpt` | 71.1 | 602.5 | 77116 | 1.660 | 0.84x |
| `trainer_full_instrumented` | 80.4 | 266.3 | 34091 | 3.755 | 0.37x |

## Notes

- `trainer_grad_monitor` and `trainer_full_instrumented` lazily compile their 
  separate monitoring step variants (`monitored_step` and `monitored_hist_step`) 
  on their first monitored step (steps 100 and 200 here). That one-time compilation 
  cost is included inside their reported wall-clock window rather than amortized 
  over thousands of training steps.
- `trainer_scan_10` compiles 10 steps into a single `jax.lax.scan` loop, cutting 
  Python dispatch overhead on Medium MLP (`0.84x`). On the short 301-step Small MLP 
  run, the extra scan compilation cost and end-of-epoch metric transfer remain visible.
- All numbers were collected on CPU (`arm64` Apple Silicon). GPU/TPU ratios will be 
  even closer to 1.0x as kernel runtime dominates host dispatch.
