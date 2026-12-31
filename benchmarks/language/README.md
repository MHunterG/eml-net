# Searching EML activations in a character transformer

[Offline report in Russian](index.html) · [Test scores](results.json) · [Validation trials](trials.csv) · [Numerical screening](screen.json) · [Direct-form follow-up](direct_check.json)

The best validation candidate was **LogGap**. Its mean test loss was **3.0255 bits per character**, compared with **3.0443 for GELU**. The previously selected Digits control **AffineBump** scored best on average in the main experiment. The ranking shifted on fresh initializations. These measurements cover a small model and a single text corpus.

## Reproduce

From the repository root with the Python environment activated, run

```sh
python -m pip install -e '.[demo,dev]'
python -m eml_net.language
for seed in 42 43 44; do
  python -m eml_net.lm_profile --seed "$seed"
done
python -m eml_net.lm_recheck
```

The first command that needs the text fetches [Tiny Shakespeare at a fixed char-rnn revision](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt) and checks SHA-256 on every read. A cached copy can be supplied with `--cache PATH`. The text and model weights stay under `artifacts/lm/`. The default output directory is `artifacts/lm/run`. To preserve past experiments, use a different `--out DIR` for the main run and the corresponding `--folder DIR` for profiling and rechecking.

The [training command](../../eml_net/language.py) records preflight failures, each search round, the decision in `selection.json` before testing, per-run scores and local state dictionaries. The optional `--steps` setting applies only to final training. The recheck uses a fixed 1,500 steps and the registered LogGap formula. The checked-in report shows the original defaults. To rebuild it from the checked-in JSON files, run `python benchmarks/language/report.py`.

## Protocol

- **Model.** [CharLM](../../eml_net/transformer.py) is a causal pre-LayerNorm transformer with 46,625 parameters, two blocks, four heads, width 48, feed-forward width 96, context 48, learned position embeddings and 65 characters. Only the two feed-forward activations use the selected tree. Attention, projections and normalization remain ordinary PyTorch operations.
- **Data.** The contiguous split contains 1,003,854 training characters and 55,770 characters each for validation and test. Each evaluation block resets the context. Every target after the first character in its section is scored once. The last partial block is padded on the right, and padding is excluded from all metrics.
- **Candidates.** The [distinct-shape generator](../../eml_net/candidates.py) produced 144 words through K=21. It excludes output-affine copies of Bump, so AffineBump is an external control. The [real-domain screen](../../eml_net/domain.py) checks for zero log arguments by inverting paths with one variable child, inspired by [NEMS inverse probes](https://github.com/MHunterG/nems/commit/00df1617e404e7a60ef4e6d3b354087cfb2d2611). It also compares values and gradients at 1,025 points on [−8, 8] in float32 and float64. Absolute and relative tolerances are both 10⁻⁴. Five words produced non-finite intermediate values and one exceeded tolerance. The screen is heuristic. The measured inputs to the selected activation reached beyond this interval.
- **Selection.** The 138 survivors were evaluated with matched initialization and training windows using validation cross-entropy on the first 12,288 validation targets. Round budgets were 40 steps × 1 seed, 120 × 2 and 320 × 3. Seeds start at 0 each round. Each trial starts from scratch. Retaining the best fifth gave 138 → 28 → 6 → 1. The search used 18,000 extra optimizer steps before final training.
- **Comparison.** Fresh initialization seeds 42–44, identical initial weights and sampled windows within seed. Each of seven models trained for 1,500 AdamW steps with learning rate 0.003, weight decay 0.01, gradient norm clipped at 1 and batch size 8. This gives 576,000 next-character targets per run, sampled with replacement. All arithmetic here uses float32 on one Apple M1 CPU thread, PyTorch 2.16.0 and Python 3.12.1. All runs share a single test excerpt with 55,769 prediction targets.

## Selected identity

The pure EML word is `11xx1EEE111E11E1EEEEE`. Writing $g(x)=\exp(x)-x$ and $a=-\ln(e-\ln(\exp(e)-e))/\exp(e)$, it evaluates to

$$\operatorname{LogGap}(x)=-\ln\left(\frac{1}{g(x)}+a\right),\qquad a\approx0.10697094135.$$

The constant comes entirely from the tree. It is fixed during training. We have $g(x)\ge1$ and $a>0$. The [Lean proof](../../formal/Net.lean) checks the identity for every real input. [The Python binding check](../../formal/check.py) also verifies the exact syntax and K=21. Floating-point implementations can still overflow on extreme inputs.

## Results

Bits per character (BPC) is mean cross-entropy in natural units divided by ln 2. Lower is better. Accuracy measures the fraction of correct top-1 next characters. Times are medians, include training only and can vary with machine load.

| Activation | Test BPC ↓ | Top-1 ↑ | Training (s) |
|---|---:|---:|---:|
| AffineBump | 3.0136 | 38.40% | 8.60 |
| LogBump | 3.0247 | 38.18% | 9.03 |
| LogGap, selected | 3.0255 | 37.99% | 9.50 |
| GELU | 3.0443 | 37.62% | 6.84 |
| SiLU | 3.0513 | 37.56% | 5.80 |
| ReLU | 3.0601 | 37.13% | 5.69 |
| Bump | 3.1525 | 35.78% | 7.91 |

The [follow-up](../../eml_net/lm_recheck.py) used seeds 45–47 and the compact PyTorch formulas from the start of training. We chose the three methods after inspecting the first comparison. This changes both initialization and implementation. It measures repeatability on the same text and cannot isolate the effect of simplifying a tree.

| Direct activation | Test BPC ↓ | Top-1 ↑ | Training (s) |
|---|---:|---:|---:|
| LogGap | 3.0118 | 38.55% | 6.71 |
| AffineBump | 3.0192 | 38.33% | 6.17 |
| GELU | 3.0410 | 38.02% | 7.80 |

## Same-weight inference

[Replay](../../eml_net/lm_profile.py) compares literal, fused, fused with checks off and compact LogGap on the original three checkpoints. All 167,307 top-1 decisions across those runs agreed. The maximum absolute logit difference for the compact implementation was below 1.3 × 10⁻⁵. Check the [first](profile-42.json), [second](profile-43.json) and [third](profile-44.json) reports for input ranges and individual times.

The timing input is eight sequences of 48 validation characters, processed together with the preceding characters supplied. Each run uses five warmups and the median of 30 timed forwards, rotating the order. The median across seeds was **2.291 ms** for checked LogGap trees, **1.255 ms** for the compact LogGap formula and **1.075 ms** for GELU. This measures a full forward pass. Autoregressive generation speed and larger models remain untested.
