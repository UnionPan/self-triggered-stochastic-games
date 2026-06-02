# Self-Triggered Two-Player Stochastic Games

Implementation of the IFAC paper
**"On Self-Triggered Two-Player Stochastic Games in Continuous-Time"**
*Yunian Pan & Quanyan Zhu, New York University.*

Two case studies are included:

| Directory | Game | Details |
|---|---|---|
| [`algorithm/`](algorithm/README.md) | Adversarial buffer control | Defender vs. adversary on a 1-D buffer with self-triggered Stackelberg policies. |
| [`algorithm/pe/`](algorithm/pe/README.md) | Pursuit–evasion | Pursuer-as-follower learning self-triggered control against a periodic LQ-Nash evader. |

The LaTeX source of the paper is at the repo root (`ifacconf.tex` + `.bib`/`.cls`/`.bst`).

## Install

```bash
pip install -r algorithm/requirements.txt
```

Requires Python 3.9+, PyTorch ≥ 2.0. GPU optional.

## Quick run

Buffer-control Stackelberg training (≈2 min smoke test):

```bash
cd algorithm
python main.py --num_iters 5 --inner_iters 5 --batch_size 64 --hidden_dim 32 --cuda
```

Pursuit–evasion training:

```bash
cd algorithm/pe
python train_pursuer_follower.py
python compare_pursuer_strategies.py
```

See the per-directory READMEs for arguments, theory, and expected results.

## Repo layout

```
.
├── algorithm/              # Buffer-control case study
│   ├── pe/                 # Pursuit–evasion case study
│   └── results/            # Training plots
├── pursuit_results/        # Pursuit-evasion plots
├── ifacconf.tex            # Paper source
└── *.png                   # Top-level result figures
```

Model checkpoints (`*.pt`, `*.zip`) and LaTeX build artifacts are gitignored;
re-run the training scripts to regenerate them.
