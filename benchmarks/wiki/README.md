# Transferring the activations to WikiText-2

[Offline interactive report in Russian](index.html) · [Large model records](results.json) · [Size control](control.json) · [Inference measurements](profile.json)

## Question

Do the activations from [Digits](../README.md) and [Tiny Shakespeare](../language/README.md) still work on a larger transformer and different text? This is a fixed comparison. The formulas and training budget were chosen before training on WikiText-2. No search runs on this corpus.

## Result for the larger model

**AffineBump led on average** with 2.2673 bits per character and 54.15% top-1 accuracy. Relative to GELU, its mean BPC was 5.03% lower and accuracy was 2.51 percentage points higher. It beat GELU on BPC for all three initializations. The per-seed improvements were 0.1466, 0.0858 and 0.1276 bits per character.

| Activation | Test BPC ↓ | Accuracy ↑ | BPC excluding marker targets ↓ | Accuracy excluding marker targets ↑ | Training (s) |
|---|---:|---:|---:|---:|---:|
| AffineBump | 2.2673 | 54.15% | 2.3469 | 52.44% | 35.7 |
| LogGap | 2.3003 | 53.49% | 2.3822 | 51.75% | 34.0 |
| LogBump | 2.3031 | 53.49% | 2.3845 | 51.75% | 35.1 |
| GELU | 2.3873 | 51.64% | 2.4743 | 49.78% | 32.2 |
| ReLU | 2.4291 | 50.85% | 2.5192 | 48.94% | 33.5 |
| SiLU | 2.4563 | 50.24% | 2.5482 | 48.29% | 34.4 |
| Bump | 2.7238 | 44.88% | 2.8319 | 42.61% | 35.1 |

LogGap, the tree chosen on Tiny Shakespeare, also improved BPC over GELU in every pair. AffineBump and Bump have related shapes but very different results here. A following linear layer with bias can absorb the output reflection, scale and shift by changing its parameters. Matching the original parameter tensors across activations gives the two networks different initial functions. This experiment measures the effect of replacing an activation under a shared training recipe. It does not establish an advantage in representational capacity.

## Matched size control

| Activation | 70,075 parameters, BPC | 1,315,867 parameters, BPC | Small accuracy | Large accuracy |
|---|---:|---:|---:|---:|
| AffineBump | 3.2293 | 2.2673 | 35.61% | 54.15% |
| LogGap | 3.2504 | 2.3003 | 35.18% | 53.49% |
| GELU | 3.2592 | 2.3873 | 35.06% | 51.64% |

The relative BPC reduction of AffineBump versus GELU grew from 0.92% to 5.03% across these two sizes. Both width and depth changed together. Three paired seeds per size on a single corpus provide a pilot comparison only. Additional sizes, longer runs and separately tuned training recipes would be needed to establish a scaling trend.

## Models

Both models predict the next Unicode character. Each block contains pre-normalized causal self-attention, residual connections and a feed-forward layer that expands to twice the hidden width. Only the feed-forward activation changes between paired trials. Parameter counts include learned token and position embeddings and a separate output projection.

| Model | Parameters | Blocks | Width | Heads | Context |
|---|---:|---:|---:|---:|---:|
| Original Tiny Shakespeare | 46,625 | 2 | 48 | 4 | 48 |
| WikiText-2 size control | 70,075 | 2 | 48 | 4 | 96 |
| WikiText-2 main experiment | 1,315,867 | 4 | 192 | 4 | 96 |

The main network has 28.2 times as many parameters as the Shakespeare model. For the size comparison, use the two WikiText-2 rows. Their vocabulary, input windows and training schedules match. The small control uses the three activations in the earlier [direct-form comparison](../language/direct_check.json).

The EML-derived functions use their compact formulas during training. [The expressions](../../eml_net/formulas.py) and [Lean identities](../../formal/Net.lean) describe the corresponding real trees. LogBump requires $x < \exp(e)$. The classifier-style full EML arithmetic is outside this experiment. All transformer projections and attention operations use standard PyTorch kernels.

## Data and evaluation

The pinned [PyTorch examples copy of WikiText-2](https://github.com/pytorch/examples/tree/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/data/wikitext-2) contains tokenized text. The loader verifies SHA-256, decodes UTF-8 and preserves the whitespace, punctuation and literal `<unk>` strings. The 283-character vocabulary comes from the training file. All three original splits remain separate.

- **Training.** 10,780,437 available characters. Every model sees 2,000 batches of six random windows of length 96. This samples 1,152,000 targets with replacement, about 10.7% of the training length. It is an early-training experiment.
- **Validation.** The learning curves use the same first 18,432 validation targets after steps 500, 1,000, 1,500 and 2,000. The final checkpoint is always evaluated. There is no early stopping.
- **Testing.** The test file contains 1,255,018 characters. We predict each character after the first exactly once. Context resets at non-overlapping 96-character block boundaries. Padding on the last block is excluded. The secondary score omits 76,090 targets inside 15,218 literal `<unk>` markers and keeps the input sequence unchanged.
- **Metrics.** Bits per character (BPC) is cross-entropy in natural units divided by ln 2. Lower is better. Top-1 accuracy measures exact character matches. Perplexities are character-level. Comparisons to published word-level scores would involve a different prediction task.

## Training and measurement

The model starts from fresh PyTorch weights for each of seeds 101–103. Within each architecture the initial parameter hashes match across activations for a given seed. An independent CPU generator seeded with the model seed plus 5,000 supplies the same windows for all variants, including both model sizes. The order of the activations rotates across seeds.

Training uses AdamW with weight decay 0.01 and gradient norm clipping at 1. The learning rate warms up linearly to 0.0015 over 100 steps and decays by cosine to 0.00015. The device was an Apple M1 with PyTorch 2.16.0 in float32. Training used MPS. Test scoring used one CPU thread and overlapped some of the training. The training clock excludes validation. Timing is sensitive to background load and thermal conditions.

Each mean score weights the three initializations equally. They reuse one fixed test text. Differences between runs describe initialization and batch-order variation, not uncertainty over unrelated corpora.

## Inference and numerical checks

One forward pass scores six sequences of 96 supplied characters. The profiler uses one CPU thread in float32, five warmup passes, then 30 timed passes with rotated model order. Each entry is the median of the three per-seed medians. These timings measure teacher-forced inference, not incremental generation. The literal EML implementation checks intermediate values for finiteness.

| Activation | Compact PyTorch (ms) | Literal EML activation (ms) |
|---|---:|---:|
| GELU | 5.205 | — |
| AffineBump | 5.942 | 19.764 |
| LogGap | 7.369 | 17.849 |
| LogBump | 7.575 | 19.819 |
| Bump | 5.822 | 15.354 |
| ReLU | 4.695 | — |
| SiLU | 5.617 | — |

The strongest model by BPC used AffineBump. It took **14.2% longer** per forward pass than GELU on this CPU. Each compact EML function was compared against its full tree with the same weights on 18,432 validation targets for each seed. Across four functions and three seeds, all 221,184 top-1 decisions agreed. The maximum absolute logit difference was below 1.67 × 10⁻⁵. On the first validation batch of 576 targets, the largest relative L2 difference in the full parameter gradient was below 1.05 × 10⁻⁶ across those twelve comparisons. These finite checks do not prove identical training trajectories.

## Reproduce

From the repository root, with the Python environment activated, run

```sh
python -m pip install -e '.[demo,dev]'
python -m eml_net.wiki
python -m eml_net.wiki_eval
python -m eml_net.wiki --control
python -m eml_net.wiki_eval --folder artifacts/wiki/control
python -m eml_net.wiki_profile
```

[Training](../../eml_net/wiki.py) uses MPS when available and otherwise CPU. Use `--device cpu` to select CPU explicitly. The files are downloaded into `artifacts/wiki/data`. Results and weights go into `artifacts/wiki/run` or `artifacts/wiki/control`. A repeat invocation skips completed models with matching configuration. Supply a separate `--out` for fresh training and pass that path with `--folder` to the other commands. For a small smoke test use `--steps 4 --out artifacts/wiki/smoke`.

[Evaluation](../../eml_net/wiki_eval.py) can cache finished checkpoints during training with `--partial`. Run it once without that flag after training to aggregate scores. Cached scores are keyed by checkpoint digest. [Profiling](../../eml_net/wiki_profile.py) compares equivalent activations on matched weights, then measures forward time. The [report builder](report.py) reads the three archived JSON files in this directory.

The repository includes aggregate and per-run records. The text files and all checkpoints remain local.
