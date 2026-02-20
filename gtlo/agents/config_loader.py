"""Configuration loading and parsing for gTLO experiments.

Provides helpers to read an INI configuration file and extract typed
parameter dictionaries for each configuration section.  Centralising this
logic here keeps ``morl_agent.py`` free from repetitive ``getint``/
``getfloat`` boilerplate and makes it easier to unit-test parameter parsing.

Typical usage::

    from gtlo.agents.config_loader import load_config, parse_general_params

    config = load_config("path/to/morl_config.ini")
    params = parse_general_params(config)
"""
import configparser
import json
from pathlib import Path


def load_config(path: str) -> configparser.ConfigParser:
    """Read an INI configuration file and return the parsed object.

    Args:
        path: Path to the ``.ini`` file.

    Returns:
        Populated :class:`configparser.ConfigParser` instance.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    config = configparser.ConfigParser()
    config.read(config_path)
    return config


def parse_general_params(config: configparser.ConfigParser) -> dict:
    """Extract parameters from the ``[general parameters]`` section.

    Args:
        config: Parsed configuration object.

    Returns:
        Dictionary with keys:
        - ``experiment_label`` (str)
        - ``env_id`` (str)
        - ``agent_type`` (str)
        - ``experiment_count`` (int)
        - ``training_steps`` (int)
        - ``eval_freq`` (int)
        - ``exp_path`` (str)
    """
    section = config['general parameters']
    return {
        'experiment_label': section.get('experiment_label'),
        'env_id': section.get('env_id'),
        'agent_type': section.get('agent_type'),
        'experiment_count': section.getint('run_count'),
        'training_steps': section.getint('steps_count'),
        'eval_freq': section.getint('eval_frequency'),
        'exp_path': section.get('experiment_storage'),
    }


def parse_morl_params(config: configparser.ConfigParser) -> dict:
    """Extract parameters from the ``[morl parameters]`` section.

    Args:
        config: Parsed configuration object.

    Returns:
        Dictionary with keys:
        - ``hypervolume_ref`` (list[float])
        - ``weights_type`` (str)
        - ``outer_loop`` (bool)
        - ``weights_count`` (int)
        - ``reward_scale`` (float)
    """
    section = config['morl parameters']
    return {
        'hypervolume_ref': json.loads(section.get('hypervolume_ref')),
        'weights_type': section.get('weights_type'),
        'outer_loop': section.getboolean('outer_loop'),
        'weights_count': section.getint('weights_count'),
        'reward_scale': section.getfloat('reward_scale', fallback=1.0),
    }


def parse_dqn_params(config: configparser.ConfigParser) -> dict:
    """Extract parameters from the ``[dqn parameters]`` section.

    Args:
        config: Parsed configuration object.

    Returns:
        Dictionary with keys:
        - ``batches_per_training`` (int)
        - ``buffer_size`` (int)
        - ``gamma`` (float)
        - ``target_network_update_freq`` (int)
        - ``extension_priorreplay`` (bool)
        - ``learning_starts`` (int)
    """
    section = config['dqn parameters']
    return {
        'batches_per_training': section.getint('dqn_batches'),
        'buffer_size': section.getint('buffer_size'),
        'gamma': section.getfloat('gamma'),
        'target_network_update_freq': section.getint('target_network_update_freq'),
        'extension_priorreplay': section.getboolean('extension_priorreplay'),
        'learning_starts': section.getint('learning_starts', fallback=1000),
    }


def parse_dst_params(config: configparser.ConfigParser) -> dict:
    """Extract parameters from the ``[DST parameters]`` section.

    Args:
        config: Parsed configuration object.

    Returns:
        Dictionary with keys:
        - ``game_id`` (str)
        - ``max_episode_steps`` (int)
        - ``render`` (bool)
        - ``transition_noise`` (float)
        - ``n_eval_episodes`` (int)
    """
    section = config['DST parameters']
    return {
        'game_id': section.get('game_id'),
        'max_episode_steps': section.getint('max_episode_steps'),
        'render': section.getboolean('render'),
        'transition_noise': section.getfloat('transition_noise', fallback=0.0),
        'n_eval_episodes': section.getint('n_eval_episodes', fallback=1),
    }


def parse_deepdrawing_params(config: configparser.ConfigParser) -> dict:
    """Extract parameters from the ``[Deep Drawing parameters]`` section.

    Args:
        config: Parsed configuration object.

    Returns:
        Dictionary with keys:
        - ``r_terms`` (list[str]) — reward term names, e.g.
          ``['rt_feeding', 'rt_thickness']``.
    """
    section = config['Deep Drawing parameters']
    return {
        'r_terms': json.loads(section.get('reward_terms')),
    }
