# Does the activation gap survive longer training?

This experiment compares GELU with the fixed AffineBump tree selected in an earlier [Digits study](../README.md). It uses the same [WikiText-2 splits](../wiki/README.md), character encoding and 96-character context as the earlier 1.32M experiment.

[Offline learning curves](index.html) · [Final scores](results.json) · [Checkpoint validation](validation.json) · [Matched inference](profile.json)

## Test results after 8,000 updates

**AffineBump kept a smaller lead at the longer budget.** Across three matched initializations the mean test loss was 1.8490 bits per character for AffineBump and 1.9002 for GELU, a relative reduction of 2.69%. The top-1 difference was 0.96 percentage points. Excluding the positions of unknown-word markers gave 1.9070 versus 1.9611 BPC, a reduction of 2.76%.

| Seed | AffineBump BPC | GELU BPC | AffineBump accuracy | GELU accuracy | Extra correct predictions |
|---|---:|---:|---:|---:|---:|
| 101 | 1.8465 | 1.8997 | 62.02% | 61.06% | 12,099 |
| 102 | 1.8391 | 1.8972 | 62.20% | 61.08% | 14,056 |
| 103 | 1.8612 | 1.9037 | 61.74% | 60.95% | 9,903 |
| Mean | **1.8490** | 1.9002 | **61.99%** | 61.03% | 12,019 |

This was a quality gain at equal training steps. Median training time on the M1 GPU was 446.5 s with AffineBump and 418.3 s with GELU. CPU scoring of other checkpoints overlapped parts of training. Training times are descriptive.

## Design

- 10,854,171 parameters, five causal pre-LayerNorm blocks, width 512, eight attention heads and feed-forward width 1,024. The vocabulary contains 283 Unicode characters from the training file. Only the feed-forward activation varies within a pair.
- The activation is the compact [AffineBump implementation](../../eml_net/modules.py). It evaluates $e-c\,e/(\exp(x)-x)$ with $c=\exp(1/(\exp(e)-1))$. All coefficients follow from the fixed 21-token tree. The [Lean identity](../../formal/Net.lean) covers real inputs. Finite-precision training and model quality are empirical questions.
- Both models in a pair start from matching parameter tensors, verified by hashes. A separate generator with seed 5,000 plus the initialization seed supplies identical windows. Order within the pair alternates. The three seeds are 101, 102 and 103.
- Each model trains from scratch for 8,000 updates with six windows per batch. This samples 4,608,000 prediction targets with replacement, four times the prior budget. Repeated windows can overlap. The corpus contains 10,780,437 training characters. This run covers a fraction of a full pass.
- AdamW, weight decay 0.01 and gradient norm clipping at 1. The learning rate warms up linearly over 300 steps to 0.00075, follows a cosine down to 0.000075 at step 6,000, then stays flat through step 8,000. The tail allows observation at a fixed, nonzero learning rate.
- The first 2,000 window batches match the earlier experiment for each seed. The width, depth, number of heads and learning rate schedule have changed. The clean comparisons are within each pair and between checkpoints of the same network. A cross-study difference cannot be attributed to size alone.

## Measurements

The online curve scores a fixed prefix of 18,432 validation targets. To check sensitivity to the short prefix, a second evaluation at steps 2,000, 6,000 and 8,000 uses one full 96-character block in six throughout the validation file, for 186,720 targets. This is a broader view of the same split. The two measurements partially overlap.

The final 8,000-step checkpoint goes to the test set for each run. Scores include all 1,255,017 next-character predictions, with causal context reset every 96 characters. An additional score excludes the 76,090 target positions inside literal `<unk>` strings. The input is unchanged. The test score does not control training or select a checkpoint.

BPC is cross-entropy divided by ln 2. Lower values are better. Top-1 accuracy counts exact character matches. The same test text is reused for every seed, so the three starts measure training variability on this corpus. Hardware is an Apple M1, float32, PyTorch 2.16.0. Training uses MPS. CPU validation and testing of completed snapshots may run while the GPU trains the next model. The recorded training seconds exclude validation and checkpoint writes and remain sensitive to system load.

## Learning curves

| Update | GELU, prefix | AffineBump, prefix | BPC reduction | GELU, spaced | AffineBump, spaced | BPC reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 2,000 | 2.51108 | 2.40478 | 4.23% | 2.42551 | 2.32688 | 4.07% |
| 6,000 | 2.03615 | 1.97807 | 2.85% | 1.95081 | 1.89529 | 2.85% |
| 7,000 | 2.00237 | 1.95011 | 2.61% | — | — | — |
| 8,000 | 1.98968 | 1.94034 | 2.48% | 1.91054 | 1.85862 | 2.72% |

Values are means over three seeds. Each percentage compares AffineBump to GELU at the same update on the same validation targets. The relative gap narrowed after the first 2,000 updates. At the final learning rate the mean spaced BPC still improved by 0.0403 for GELU and 0.0367 for AffineBump. Both were learning at the end of the run. The data support a difference at a fixed budget and leave the outcome after convergence open.

## Inference and gradient checks

One forward pass on a single M1 CPU thread, scoring six sequences of 96 supplied characters, took **25.75 ms** with compact AffineBump, **23.47 ms** with GELU and **70.23 ms** with the checked literal AffineBump tree. The compact form took 9.72% longer than GELU. The profiler rotates order, warms up for five passes, takes the median of 30 measurements per seed, then the median across seeds. This measures teacher-forced inference in float32.

On the first 18,432 validation targets of each AffineBump checkpoint, replacing the compact activation by the literal EML tree left all 55,296 top-1 decisions unchanged. The largest absolute logit difference was below 3.06 × 10⁻⁵. On the first validation batch, the largest relative L2 difference in the full parameter gradient across the three comparisons was below 1.93 × 10⁻⁶. These checks cover fixed trained weights. The training runs used the compact form.

## Reproduce

From the repository root in an activated Python 3.12 environment, run

```sh
python -m pip install -e '.[demo,dev]'
python -m eml_net.scale
python -m eml_net.scale_eval
python -m eml_net.wiki_profile --folder artifacts/scale/run
python benchmarks/scale/report.py --folder artifacts/scale/run
```

Open `artifacts/scale/index.html` in a browser. For live progress, start the training command first, then in two additional terminals run

```sh
python -m eml_net.scale_eval --watch
python benchmarks/scale/report.py --folder artifacts/scale/run --watch
```

The two watchers wait for snapshots and finish after the final scores are written. Stop the watchers manually if abandoning a training run. The report refreshes once per minute while live. To regenerate the public report from the archived data alone, use `python benchmarks/scale/report.py --out artifacts/scale/archive.html`.

The same training command resumes after an interruption. Every validation checkpoint saves model and AdamW state atomically. Sampling offsets are replayed from the same seed. The most recent recovery file is removed after that model completes. Weights at 25%, 75% and 100% of the budget stay in the local run directory, along with the logs. Use a new directory via `--out` for a new experiment, and pass the same path via `--folder` to evaluation, profiling and reporting. The two WikiText-2 experiments share a checksum-verified local data cache. No corpus or weights are distributed here.
