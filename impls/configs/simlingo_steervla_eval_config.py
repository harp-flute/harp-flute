"""Frozen SteerVLA with an InternVL2 planner and SimLingo action model."""

from configs.simlingo_steervla_cast_relabel_train_config import apply_simlingo_steervla
from configs.steervla_rollout_base import rollout_only_config


def get_config():
    config = rollout_only_config(
        gpu_rank=0, checkpoint="", actor_config="", include_ego_history=False
    )
    apply_simlingo_steervla(config.steervla)
    return config
