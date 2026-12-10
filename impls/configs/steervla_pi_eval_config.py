"""Frozen SteerVLA-π with OpenPI planning and action generation."""

import os

from configs.steervla_rollout_base import rollout_only_config


def get_config():
    return rollout_only_config(
        gpu_rank=0,
        checkpoint=os.environ.get("OPENPI_CHECKPOINT", ""),
        actor_config=os.environ.get(
            "OPENPI_ACTOR_CONFIG", "pi05_steervla_cot_simplified_reasoning_no_ego_history"
        ),
        include_ego_history=False,
    )
