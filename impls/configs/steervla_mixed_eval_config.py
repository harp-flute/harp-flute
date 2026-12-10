"""Frozen InternVL2 planner with a pi0.5 action expert."""
import os
import sys

from configs.steervla_pi_eval_config import get_config as get_pi_config


def get_config():
    config = get_pi_config()
    config.steervla.hl_provider = 'internvl2'
    config.steervla.hl_checkpoint = os.environ.get("STEERVLA_HL_CHECKPOINT", "")
    config.steervla.hl_python = os.environ.get("STEERVLA_HL_PYTHON", sys.executable)
    config.steervla.actions_per_model_query = 3
    config.steervla.debug_noise = False
    return config
