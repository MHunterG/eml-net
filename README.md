# eml-net

Train a small neural network whose scalar forward computations use a single binary operation,

$$E(a,b)=\exp(a)-\ln(b).$$

Convert a trained PyTorch classifier to these trees with its weights intact, or train the trees from scratch and turn the result back into ordinary PyTorch layers. [NEMS](https://github.com/MHunterG/nems) supplies the search and proof infrastructure. The PyTorch package runs independently.

**First experiment.** On five splits of handwritten digits, conversion preserved every one of 1,800 test predictions. Training a separate EML network from scratch reached 96.5% mean accuracy, the same as the Tanh baseline. The literal interpreter was much slower. [Measurements and limitations](#digits-experiment) · [Инструкция на русском](README.ru.md)

## Longer training at 10.85M parameters

[Long-run comparison](benchmarks/scale/README.md) · [Interactive report](benchmarks/scale/index.html)

This paired experiment uses WikiText-2, five transformer blocks and a width of 512. GELU and AffineBump start from identical weights within each of three seeds. Training runs for 8,000 updates with a constant final learning rate for the last 2,000. The script can resume from saved model and AdamW state.

AffineBump reduced mean test bits per character by 2.69% and increased top-1 accuracy from 61.03% to 61.99%. Its compact forward pass took 9.72% longer on one M1 CPU thread. The advantage narrowed during training. Both validation curves were still improving at the end.

```sh
# After installation from the instructions below
python -m eml_net.scale
python -m eml_net.scale_eval
python -m eml_net.wiki_profile --folder artifacts/scale/run
python benchmarks/scale/report.py --folder artifacts/scale/run
```

## WikiText-2 transfer

[The larger transformer study](benchmarks/wiki/README.md) runs seven fixed activations with 1,315,867 parameters on WikiText-2. AffineBump reached 54.15% top-1 character accuracy, compared with 51.64% for GELU. This measures early training on a single corpus. A two-block control keeps the same vocabulary, 96-character context, training windows and optimizer budget. The [interactive report](benchmarks/wiki/index.html) compares both sizes, all three starts and scores with and without unknown-word marker targets. Open it locally after cloning.

```sh
# After installation from the instructions below
python -m eml_net.wiki
python -m eml_net.wiki_eval
python -m eml_net.wiki --control
python -m eml_net.wiki_eval --folder artifacts/wiki/control
python -m eml_net.wiki_profile
```

## Character transformer on Tiny Shakespeare

[The language experiment](benchmarks/language/README.md) searches for feed-forward activations inside a two-block causal transformer. LogGap, the selected 21-token tree, achieved 3.0255 test bits per character on Tiny Shakespeare averaged over three starts. GELU reached 3.0443 and the earlier Digits activation AffineBump reached 3.0136. Lower is better. Compact LogGap inference was slower than GELU on this CPU. Open [the offline report](benchmarks/language/index.html) locally to compare runs.

```sh
# After installation from the instructions below
python -m eml_net.language
python -m eml_net.lm_profile
```

## Search for an activation

[The search experiment](benchmarks/README.md) screened 351 candidate trees and ranked them by held-out validation loss. Across five outer folds it selected a shifted, scaled Bump or its reflection. The pooled accuracy was 96.52% compared with 96.30% for Bump. A second search excluded that family and selected LogBump. [Download the interactive report](https://raw.githubusercontent.com/MHunterG/eml-net/main/benchmarks/report.html) or open `benchmarks/report.html` locally.

## Run it

Python 3.11+ and PyTorch. The demo uses the digits dataset packaged with scikit-learn and runs on CPU.

```sh
git clone https://github.com/MHunterG/eml-net.git
cd eml-net
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo,dev]'
python -m pytest -q
python -m eml_net.demo --seed 42 --out artifacts/digits/42
python -m eml_net.search
python -m eml_net.profile artifacts/activation-search
```

The demo and search commands write JSON reports and PyTorch state dictionaries. Profiling compares execution modes on the saved weights. Each run uses the same filenames within its output directory. Use a fresh directory to keep earlier runs.

## Convert a trained classifier

```python
import torch
from eml_net import convert, to_torch
from eml_net.demo import classifier, digits

model = classifier()
model.load_state_dict(
    torch.load("artifacts/digits/42/tanh.pt", map_location="cpu", weights_only=True)
)
model.eval()
eml = convert(model)  # full EML
hybrid = convert(model, mode="activation")  # ordinary linear layers
linear = convert(model, mode="linear")  # ordinary activation
restored = to_torch(eml)
_, _, test, _ = digits(42)
with torch.no_grad():
    x = test[:32]
    torch.testing.assert_close(eml(x), model(x), rtol=0, atol=1e-10)
    torch.testing.assert_close(restored(x), model(x))
```

`convert` makes an independent copy. It preserves state-dict keys, tied parameters and training flags. Supported modules are plain `nn.Sequential`, `nn.Linear`, `nn.Flatten`, `nn.Identity`, `nn.Tanh`, `nn.Sigmoid`, out-of-place `nn.SiLU`, the four Bump variants, `LogGap` and `EMLTree`. Unknown modules raise an error. Use plain modules without hooks or custom forward logic. The converter does not trace arbitrary Python models. `to_torch` recognizes only the built-in formulas.

## Train in EML

```python
from torch import nn
from eml_net import Bump, convert, to_torch

net = convert(nn.Sequential(nn.Linear(64, 24), Bump(), nn.Linear(24, 10)).double())
# Train net.parameters() with a PyTorch optimizer. See eml_net/demo.py.
inference_model = to_torch(net.eval())
```

Inputs and learned weights are variables. The only constant leaf is 1. In the default forward pass, [EMLLinear](eml_net/modules.py) broadcasts inputs and weights, evaluates an EML product per pair and reduces the products with a balanced tree of EML additions. The bias also uses EML addition. Ordinary tensor indexing and reshaping route the values. Autograd, cross-entropy, Adam and classification by argmax are outside the EML forward arithmetic.

The demo activation is

$$B(x)=\frac{e}{\exp(x)-x}.$$

It peaks at zero and decays asymmetrically. Its denominator is at least one because $\exp(x)\ge 1+x$. In postfix form it is `111E1EExx1EEE1E`. [The formulas](eml_net/formulas.py) are expanded before evaluation. [The evaluator](eml_net/trees.py) shares identical subtrees. K counts every occurrence, including duplicates.

### Numerical limits

Use float64 and small, normalized inputs. Even mathematically valid real trees can overflow, lose precision through cancellation or underflow in floating point. The interpreter checks inputs and every node for non-finite values by default. Reserve `check_finite=False` for timing the same inputs after a checked pass. Finite values can still be inaccurate. Validate converted outputs and gradients on your own data.

For addition the implementation offsets its two arguments by opposite amounts $\pm(\exp(e)-1)$ before evaluating a sum. This reduces overflow in positive partial sums. Optional `convert(model, fuse=True)` evaluates $E(a,E(b,1))$ as $\exp(a)-b$ directly. The default experiment uses the literal trees. Large layers can require substantial memory because every input-weight pair is materialized.

## Digits experiment

Each run uses a 64 → 24 → 10 classifier with 1,810 parameters, 1,437 training images and 360 held-out images. Pixel values are divided by 16 and shifted by −0.5. We use 250 Adam steps, learning rate 0.01, batches of 32 sampled with replacement, and matching initial weights and batch indices across the three training runs in each split. The seed controls the stratified split, initialization and sampling. Test sets across seeds overlap.

| Seed | Tanh correct | Converted Tanh | EML Bump | Direct Bump | Bump after conversion back |
|---:|---:|---:|---:|---:|---:|
| 42 | 348 | 348 | 353 | 353 | 353 |
| 43 | 351 | 351 | 347 | 347 | 347 |
| 44 | 350 | 350 | 347 | 347 | 347 |
| 45 | 347 | 347 | 350 | 350 | 350 |
| 46 | 341 | 341 | 340 | 340 | 340 |
| Mean accuracy | 96.5% | 96.5% | 96.5% | 96.5% | 96.5% |

- **Conversion.** A trained Tanh network was expanded without another optimizer step. The largest absolute logit difference was 1.36 × 10⁻¹³ or less. All top-1 predictions matched.
- **Training.** The EML Bump network and an independently trained ordinary PyTorch implementation of the same function agreed on every test prediction. Neither activation won consistently across seeds.
- **Deployment.** Replacing the trained Bump trees with their PyTorch equivalents changed zero predictions. The maximum absolute logit difference was below 2.4 × 10⁻¹³.

The [raw reports](benchmarks/digits.json) were measured on Apple M1, one CPU thread, Python 3.12.1, PyTorch 2.16.0, NumPy 2.6.0 and scikit-learn 1.10.0. The median full pass over 360 test images took 148 ms for literal EML Bump and 0.24 ms for the same trained weights after lowering to PyTorch. Each timing uses the median of three passes after a warmup, then the median across seeds. EML timings include the Python interpreter and per-node finite checks. The experiment establishes feasibility on this small problem. It shows no acceleration or compression.

```sh
for seed in 42 43 44 45 46; do
  python -m eml_net.demo --seed "$seed" --out "artifacts/digits/$seed"
done
```

## Recover the activation with NEMS

Given a neighboring checkout of [NEMS at 5fa7b3b](https://github.com/MHunterG/nems/tree/5fa7b3be1fb82118e36026589622504c6742dea7) and a C++17 compiler, run

```sh
python -m eml_net.recover ../nems
```

The [recovery example](eml_net/recover.py) samples a chosen target at eight points. Dense-K receives only the samples and recovers the 15-token tree. The example compares values and derivatives on 4,097 points in [−8, 8] and checks whether the word matches the one proved in Lean. This is a recovery test with a known target.

Load any unary or binary candidate with `EMLTree.from_dense_k("run.json", index=0)` or use `EMLTree("xyE")` directly. The evaluator is real-only. NEMS can return candidates that require complex or extended arithmetic, so numerical agreement from the solver alone is insufficient.

## Verify the formulas in Lean

[Net.lean](formal/Net.lean) imports the strict real evaluator through NEMS. Its ten scalar theorems cover shifted addition, multiplication, four Bump variants, LogGap, sigmoid, tanh and SiLU. LogBump requires x < exp(e). [check.py](formal/check.py) reads the actual Python words, parses each into an ordered syntax tree with NEMS and asks Lean to check structural equality and the node count for each theorem.

```sh
# Only needed once per NEMS checkout. Downloads Lean and Mathlib.
make -C ../nems lean
python formal/check.py ../nems
```

| Template | ADD | MUL | BUMP | AFFINE_BUMP | NEG_AFFINE_BUMP | LOG_BUMP | LOG_GAP | SIGMOID | TANH | SILU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Expanded K | 83 | 147 | 15 | 21 | 21 | 21 | 21 | 97 | 377 | 915 |

These are explicit constructions. Minimal lengths remain unknown here. The proofs concern mathematical real arithmetic. PyTorch execution, gradients, control flow and floating-point roundoff are tested separately.

## Background

The operator and real addition construction come from A. Odrzywołek's [EML paper](https://arxiv.org/abs/2603.21852) and [reference implementation](https://github.com/VA00/SymbolicRegressionPackage/tree/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit). The product expands the factorization used in [NEMS' real division construction](https://github.com/MHunterG/nems/tree/5fa7b3be1fb82118e36026589622504c6742dea7/experiments/bounds). The [NEMS formal library](https://github.com/MHunterG/nems/tree/5fa7b3be1fb82118e36026589622504c6742dea7/formal) and its upstream Lean dependency are needed only to replay the proofs.
