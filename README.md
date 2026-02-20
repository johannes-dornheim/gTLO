# gTLO
generalized multi-objective deep reinforcement learning algorithm

## Installation

### Prerequisites

gTLO uses TensorFlow 1.x and stable-baselines v2, both of which require a manual
installation step because they depend on legacy CUDA/cuDNN toolchains.

**(1) Install TensorFlow ≤ 1.14** (GPU recommended):

```bash
conda install tensorflow-gpu=1.14  # Python ≤ 3.7 required for TF 1.x
```

**(2.a) Deep-Sea Treasure environment** — install FruitAPI:

Follow the instructions at <https://github.com/garlicdevs/Fruit-API>, then
install the fork used by this project:

```bash
pip install git+https://github.com/johannes-dornheim/Fruit-API
```

**(2.b) Deep Drawing environment** — install gym\_fem:

Requires Abaqus (v6.14+; student version is sufficient).  Follow the
instructions at <https://github.com/johannes-dornheim/Reinforce-FE>.

**(3) Install gTLO**

With `pip`:

```bash
pip install .
```

With [`uv`](https://github.com/astral-sh/uv) (recommended for development):

```bash
uv sync
```

---

## Development Setup

Install the package together with all development dependencies (pytest, ruff,
pytest-cov):

```bash
uv sync --extra dev
# or
pip install -e ".[dev]"
```

Run the linter:

```bash
ruff check gtlo/
```

Run the test suite:

```bash
pytest
# with coverage report:
pytest --cov=gtlo --cov-report=term-missing
```

---

## Run presets / reproduce paper results

Experiments are managed by `gtlo/agents/morl_agent.py` and configured through
`.ini` files.  To reproduce the results presented in the gTLO paper, use the
preset configurations below.

### DST (Deep-Sea Treasure)

```bash
# gTLO
python gtlo/agents/morl_agent.py --config gtlo/agents/preset_configs/DST_gTLO_250ksteps.ini

# outer-loop gTLQ
python gtlo/agents/morl_agent.py --config gtlo/agents/preset_configs/DST_gTLO_outerloop_25kSteps.ini

# gLinear baseline
python gtlo/agents/morl_agent.py --config gtlo/agents/preset_configs/DST_gLinear_250kSteps.ini
```

The dTLQ baseline agent is available at
<https://github.com/johannes-dornheim/Fruit-API> (`study_starter.py`).

### Deep Drawing

```bash
# gTLO
python gtlo/agents/morl_agent.py --config gtlo/agents/preset_configs/DeepDrawing_gTLO.ini

# gLinear baseline
python gtlo/agents/morl_agent.py --config gtlo/agents/preset_configs/DeepDrawing_gLinear.ini
```

---

## Cite

```bibtex
@misc{https://doi.org/10.48550/arxiv.2204.04988,
  author    = {Dornheim, Johannes},
  title     = {gTLO: A Generalized and Non-linear Multi-Objective Deep Reinforcement Learning Approach},
  publisher = {arXiv},
  year      = {2022},
  doi       = {10.48550/ARXIV.2204.04988},
  url       = {https://arxiv.org/abs/2204.04988},
}
```
