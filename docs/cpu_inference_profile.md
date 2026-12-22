# CPU AI-PODEM inference profile (balerion)

All timings in this note are **RANDOM-INIT**. No trained `.pth` / `.pt`
checkpoint was present in the repository or under `/home/chinthanaw`. The
profile used a default-size model (`model_dim=512`, 3 encoder layers, 3
interaction layers, 4 heads) with randomly initialized weights.

Host: `balerion`, Intel Core i5-6500, 4 cores, CPU-only PyTorch 2.14.1.
DeepGate was absent, so embeddings were zeros.

Machine-readable source: `docs/cpu_inference_profile.json`.

## End-to-end timings

Faults were chosen from those whose fan-in contained at least one
reconvergent pair, so the transformer forward path ran.

| Circuit | Gates | Faults timed | Mean e2e | Model forward | Feature + predict | Forward share | Overhead share | Faults/hour | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c17 | 23 | 4 | 18.84 ms | 5.69 ms | 3.74 ms | 30.2% | 69.8% | 191,120 | 406 MB |
| c7552 | 11,342 | 4 | 228.06 ms | 5.86 ms | 3.64 ms | 2.6% | 97.4% | 15,785 | 425 MB |
| b19 | 231,290 | 4 | 63,634 ms | 5.77 ms | 697.36 ms | 0.01% | 99.99% | 56.6 | 1,046 MB |

On every measured circuit the transformer forward pass is a few milliseconds.
Python PODEM, reconvergent-pair enumeration, and feature assembly dominate.
On `b19` the solver enumerated tens of thousands of pairs per timed fault.

## Cheap CPU optimizations

| Knob | Measured forward time |
| --- | ---: |
| `torch.set_num_threads(1)` | 10.00 ms |
| `torch.set_num_threads(2)` | 7.15 ms |
| `torch.set_num_threads(4)` | 5.62 ms |
| Two regions sequential | 11.72 ms |
| Two regions batched | 7.58 ms |
| int8 dynamic quantization of Linear layers | incompatible with the nested-tensor encoder forward |

Thread count 4 and region batching help the forward pass. They do not remove
the Python ATPG overhead that dominates end-to-end time.

## Extrapolation (RANDOM-INIT, balerion CPU)

These are arithmetic extrapolations from the measured means, not new ATPG
campaigns.

| Workload | Using c7552 mean 0.228 s/fault | Using b19 mean 63.63 s/fault |
| --- | ---: | ---: |
| ~2,500 classic-timeout faults | ~9.5 min | ~44.2 h |
| ~20,000 Atalanta-aborted faults | ~1.27 h | ~353.5 h |

The retained Atalanta-aborted pool is 74% `b19`, so the b19 column is the
relevant scale for that pool unless pair enumeration is capped.

## GPU vs CPU for inference

GPU hosts are unnecessary for inference. The measured bottleneck is Python
pair search and PODEM, not transformer FLOPs. Training still needs a GPU if
the original batch sizes are reused. A trained checkpoint is still required
before any rescue-rate number can be regenerated.
