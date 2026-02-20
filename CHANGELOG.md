# Changelog

All notable changes to gTLO are documented here.

## [Unreleased] — 2026-02-20

### Added
- `pyproject.toml` — central project metadata, dependency declarations, and
  tool configuration (ruff, pytest, coverage).
- `.python-version` — pins Python 3.10 for uv/pyenv reproducibility.
- `.github/workflows/ci.yml` — GitHub Actions CI: ruff lint + pytest via uv.
- `gtlo/agents/config_loader.py` — typed helpers for reading INI config files
  (`load_config`, `parse_general_params`, `parse_morl_params`,
  `parse_dqn_params`, `parse_dst_params`, `parse_deepdrawing_params`).
- `gtlo/agents/env_factory.py` — factory functions for building training and
  evaluation environments (`build_training_env`, `build_eval_env`,
  `build_dst_games`).
- `gtlo/sb_customizations.py` — canonical module (renamed from the
  misspelled `sb_costumizations.py`).
- `refactoring_plan.md` — full refactoring roadmap.
- `CHANGELOG.md` — this file.

### Changed
- `setup.py` — slimmed to a PEP 517 shim; all metadata lives in
  `pyproject.toml`.
- `README.md` — added uv install instructions, development setup section,
  and corrected `morl_agent.py` entry-point paths.
- `gtlo/fruityGym.py`:
  - Fixed identity-comparison bug: `named_game is 'van2014multi'` →
    `named_game == 'van2014multi'` (always evaluated to `False` before).
  - Replaced `print()` calls with `logging`.
  - Added module docstring and Google-style docstrings to all classes and
    public methods.
  - Removed commented-out dead code.
- `gtlo/helpers.py`:
  - Replaced `print()` calls with `logging`.
  - Removed dead `all_rs = False` / `if all_rs:` branch.
  - Added module docstring and Google-style docstrings.
- `gtlo/sb_customizations.py` (previously `sb_costumizations.py`):
  - Extracted architecture size constants: `_CONV_FILTERS_*`, `_FC_*_UNITS`,
    `_GTLO_MIN_PENALTY`.
  - Reduced `CnnPolicyExtendedDST` / `CnnPolicyExtendedDeepDrawing`
    duplication via shared `_CnnPolicyExtendedBase`.
  - Replaced `print()` calls with `logging`.
  - Translated German TODO comment to English.
  - Added module, class, and method docstrings.
- `gtlo/build_graph_conditioned_extension.py`:
  - Extracted magic-number constants: `_QT_CLIP_MIN`, `_QC_MASK_FILL`.
  - Removed development `print()` statement for threshold shape debugging.
  - Added module docstring and Google-style docstrings to all functions.
- `gtlo/sb_callbacks.py`:
  - Fixed bare `except:` → `except Exception as exc` (was silently
    swallowing all exceptions).
  - Replaced `print()` calls with `logging`.
  - Added module and Google-style class docstrings.
- `gtlo/morl_gym_fem.py`:
  - Added module docstring and Google-style class/method docstrings.
  - Added `_VALID_REWARD_TERMS` constant for clearer assertion messages.
- `gtlo/__init__.py`:
  - Added module docstring explaining the package's gym-registration side
    effect.
- `gtlo/agents/morl_agent.py`:
  - Delegated config parsing to `config_loader` module.
  - Delegated environment construction to `env_factory` module.
  - Fixed shadowed `logger` variable (gym logger vs stdlib logger).
  - Updated import to use `sb_customizations` (corrected spelling).
  - Added `_configure_logging()` and module docstring.
- `gtlo/agents/random_agent.py`:
  - Added module docstring and class docstring.

### Deprecated
- `gtlo/sb_costumizations.py` — re-exports everything from
  `gtlo.sb_customizations` with a `DeprecationWarning`.  Will be removed in
  a future release.
