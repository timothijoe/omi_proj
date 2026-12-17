"""Flow Matching and group-relative policy optimization plugin.

The algorithm implementation remains in ``omi_hil_rl.training`` so existing
simulation scripts and checkpoints keep their original import path.
"""

from omi_hil_rl.training.flow_matching import ActionFlow, FlowActorCritic
from omi_hil_rl.training.flow_grpo import (
    draw_path,
    grpo_loss,
    group_advantages,
    log_probability,
    sde_transition,
)

__all__ = [
    "ActionFlow",
    "FlowActorCritic",
    "draw_path",
    "grpo_loss",
    "group_advantages",
    "log_probability",
    "sde_transition",
]
