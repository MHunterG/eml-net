# Selecting EML activations on Digits

The task is to choose a unary tree from measured validation performance. In contrast, the [NEMS recovery example](../eml_net/recover.py) starts with eight values of a known target.

[Open the offline report](report.html) locally after cloning. The report is self-contained and includes the activation curves, their derivatives, fold scores and timings. The graph follows the selected fold. The timing table always uses the single-split checkpoint named in the corresponding profile.

## Reproduce

From the repository root, install `python -m pip install -e '.[demo,dev]'`. All commands run on CPU. Keep each experiment in its own output directory because repeated commands reuse filenames.

```sh
python -m eml_net.search
python -m eml_net.search --distinct
python -m eml_net.search --cv
python -m eml_net.search --cv --distinct
python -m eml_net.profile artifacts/activation-search --seed 42
python -m eml_net.profile artifacts/activation-search-distinct --seed 42
python -m eml_net.profile artifacts/activation-search-cv/fold-1 --seed 42
```

The two single-split runs write to `artifacts/activation-search` and `artifacts/activation-search-distinct`. A CV run appends `-cv` and stores a separate directory for each fold. Each search writes per-round scores to `trials.csv`, saves the locked choice in `selection.json`, then trains fresh classifiers and writes `search.json` and five `winner-*.pt` state dictionaries. Pass `--out DIR` to choose another location. A fast check with `--max-k 15` uses 14 candidates here.

## How the search works

1. [Generate short expressions](../eml_net/candidates.py). Combine previously computed subtrees in increasing order of K, the number of postfix tokens. The only possible tokens are `1`, `x` and `E`. At each of 65 equally spaced inputs from −8 to 8, carry the value and derivative. For children a and b the new derivative is exp(a) a′ − b′/b. Keep the first representative for values and derivatives rounded to seven decimals.
2. **Screen for numerical problems.** Require the left argument on the grid to stay in [−70, 20], the right argument above 10⁻¹⁴, and absolute intermediate values and derivatives at most 10⁸. A finished activation must have absolute output below 4, absolute slope below 8, output range greater than 0.1 over [−1, 1] and derivative range greater than 0.05 over the grid. These are heuristics. They can merge different functions and miss singularities. The checked PyTorch interpreter remains active during training.
3. **Optional shape filter.** With `--distinct`, center the values, divide both the centered values and slopes by the signed largest deviation, and compare at six decimals. Retain one representative per shape and omit the existing Bump family. This filter applies only to finished activations. It removes output shifts, rescalings and reflections on the probe grid. These transformations can still affect optimization.
4. [Successive halving](../eml_net/search.py). Train classifiers with ordinary linear layers and an EML activation. At each round start fresh from paired weights and batch orders. Rank by mean validation cross-entropy, resolving ties by smaller K then lexical order. Discard non-finite trials and keep the best fifth, rounded up. The last round selects one word. If all trials fail, the run stops with the log and no winner.

| Round | Adam steps | Initializations | Main pool | Distinct shapes |
|---|---:|---:|---:|---:|
| 1 | 20 | 1 | 351 → 71 | 144 → 29 |
| 2 | 80 | 2 | 71 → 15 | 29 → 6 |
| 3 | 250 | 3 | 15 → 1 | 6 → 1 |

In the single split (seed 2027), 1,149 images are used for fitting, 288 for selection, and 360 for testing. The finalists are selected by validation loss alone. The defaults use K ≤ 21, a 64 → 24 → 10 classifier, pixel scaling to [−0.5, 0.5], Adam at 0.01 and batches of 32. The final choice and controls train for 250 steps on the combined training and validation images with initialization seeds 42–46. All controls use the same minibatches and initial weights. The search incurs additional training cost.

## What was selected

Let $B(x)=e/(\exp(x)-x)$ and $c=\exp(1/(\exp(e)-1))\approx 1.07321$.

| Implementation | Formula | Postfix tree |
|---|---|---|
| AffineBump | $e-cB(x)$ | `1111E11EEExx1EEE1E1EE` |
| NegAffineBump | $cB(x)-e$ | `111E11EEExx1EEE11E1EE` |
| LogBump | $B(x)-\ln(\exp(e)-x)$ | `111E1EExx1EEE11Ex1EEE` |

The first two are affine transformations of Bump. A following linear layer with bias can absorb them by changing its parameters. The distinct-shape variant was added after recognizing this relationship in the first experiment. LogBump has a real domain restriction **x < exp(e) ≈ 15.15426**. The three closed forms and their domains are [checked in Lean](../formal/Net.lean). The registered direct implementations are used for conversion and profiling only. Candidate generation is independent of the selected words.

## Evaluation

For nested cross-validation each of five disjoint outer folds is held out in turn. Selection restarts on the remaining four folds with a fresh 20% internal validation split. Each image supplies five test predictions, one per initialization. Fold averages are weighted by test size. The figures below describe the **search procedure**, which can choose different trees across folds.

| Method | Outer accuracy | Cross-entropy | Single-split accuracy |
|---|---:|---:|---:|
| Main search | 96.52% | 0.1209 | 95.72% |
| Distinct shapes | 96.45% | 0.1249 | 95.50% |
| Bump | 96.30% | 0.1746 | 94.67% |
| Tanh | 96.19% | 0.1300 | 95.33% |
| SiLU | 95.45% | 0.1435 | 95.33% |
| ReLU | 95.36% | 0.1520 | 94.78% |

The main search chose AffineBump in three folds and its negative in two. The distinct-shape search chose LogBump five times. The margins are small, and all measurements use one dataset. The single split, nested folds and earlier demo reuse images. They are exploratory comparisons.

| Records | Search | Distinct |
|---|---|---|
| Validation trials | [CSV](search/trials.csv) | [CSV](distinct/trials.csv) |
| Single split | [JSON](search/search.json) | [JSON](distinct/search.json) |
| Outer folds | [JSON](search/cv.json) | [JSON](distinct/cv.json) |
| Matched timings | [JSON](search/profile.json) | [JSON](distinct/profile.json) |

## Inference modes

Run `python -m eml_net.profile DIR` on a search or demo directory containing weights. The profiler reuses one checkpoint for all measurements. Each checked variant runs before its unchecked counterpart. Output includes changed predictions and maximum logit differences from the checked activation-only model. Unknown trees lack a direct implementation and skip the last two modes. Failed variants are identified in the JSON file.

| Checkpoint | Ordinary PyTorch | EML activation | EML linear layers | Full EML | Full fused, checks off |
|---|---:|---:|---:|---:|---:|
| [Bump](profile-bump.json) | 0.209 | 1.045 | 147.189 | 148.830 | 25.918 |
| [AffineBump](search/profile.json) | 0.258 | 1.099 | 154.117 | 150.368 | 26.200 |
| [LogBump](distinct/profile.json) | 0.342 | 1.190 | 155.407 | 154.413 | 26.359 |

Times are milliseconds for 360 examples, batch size 32. Each entry is the median of three passes after warmup. Apple M1, one CPU thread, float64, PyTorch 2.16.0. Within each row all ten modes agreed on class predictions. Bump uses the original demo split with seed 42. The other rows use the search split with seed 2027. Timing noise can exceed small differences. The checked modes include per-node finite checks. No acceleration over ordinary PyTorch was observed.

Run `python benchmarks/report.py` to rebuild the offline report in `artifacts/report.html` from these records. GitHub displays the HTML source. Open the saved file in a browser to use the controls.
