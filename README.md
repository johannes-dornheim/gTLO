# gTLO

Generalized multi-objective deep reinforcement learning algorithm.

## Installation (Conda-first, default)

This repository targets a legacy TensorFlow 1.x stack. The default and
supported installation flow is Conda with Python 3.6.

1. Create the environment from the repository spec:

```bash
conda env create -f environment.yml
conda activate gtlo-py36
```

2. Install this package in editable mode without re-resolving dependencies:

```bash
pip install -e . --no-deps
```

### Optional environment dependencies

Deep-Sea Treasure (DST / FruitAPI):

Run the following manual steps:

```bash
pip install pygame==1.9.6
git clone https://github.com/johannes-dornheim/Fruit-API .vendor/Fruit-API
pip install --no-deps -e .vendor/Fruit-API
```

Do not install FruitAPI with plain `pip install git+...` in this project env.
Its upstream dependency pins can downgrade `tensorflow`, `gym`, `numpy`, and
`pillow` away from the gTLO-tested versions.

Deep Drawing (`gym_fem`) requires Abaqus (v6.14+). Follow:
<https://github.com/johannes-dornheim/Reinforce-FE>

### Notes

- `pip`-only / `uv`-only installation is not the primary supported path for this
  repository because legacy TF1-era dependencies often break modern resolvers.
- `pyproject.toml` is retained for packaging metadata, but environment creation
  should be done with Conda.

---

## Development setup

Use the same Conda environment (`gtlo-py36`) and run:

```bash
pytest
pytest --cov=gtlo --cov-report=term-missing
```

If you want to run Ruff, use a separate modern lint environment
(Ruff itself does not target Python 3.6 runtimes).

---

## Run presets / reproduce paper results

Experiments are managed by `gtlo/agents/morl_agent.py` and configured through
`.ini` files.

### DST (Deep-Sea Treasure)

Ensure the output directory exists:

```bash
python -c "import os; os.makedirs('experiment_out', exist_ok=True)"
```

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

### DST troubleshooting

- `ModuleNotFoundError: No module named 'fruit.envs'`
  Use editable install from a source checkout:
  `pip install --no-deps -e .vendor/Fruit-API`
- `FileNotFoundError ... fruit/.../fonts/font.ttf`
  The FruitAPI install is missing data assets; reinstall from source checkout as above.
- Environment suddenly downgraded (e.g. `tensorflow 1.12`, `gym 0.9`, `numpy 1.16`)
  Re-sync with `environment.yml`, then reinstall FruitAPI with `--no-deps`.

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
