"""StereoTacFormer and its episode-boundary Residual RLPD plugin.

Model implementations remain in ``a_insertion.multirate`` to preserve the
validated actor, worker, checkpoint and model-loader entrypoints.
"""

from omi_hil_rl.a_insertion.multirate.model import CachedPolicy
from omi_hil_rl.a_insertion.multirate.residual_rlpd import (
    ResidualRLPDConfig,
    ResidualRLPDLearner,
    compute_step_smoothness_cost,
    encode_episode_for_residual,
)
from omi_hil_rl.a_insertion.multirate.residual_worker import ResidualRLPDWorker
from omi_hil_rl.a_insertion.multirate.stereo_tacformer import (
    StereoTacFormerCachedPolicy,
    StereoTacFormerPolicy,
    save_stereo_tacformer_checkpoint,
)

__all__ = [
    "CachedPolicy",
    "ResidualRLPDConfig",
    "ResidualRLPDLearner",
    "ResidualRLPDWorker",
    "StereoTacFormerCachedPolicy",
    "StereoTacFormerPolicy",
    "compute_step_smoothness_cost",
    "encode_episode_for_residual",
    "save_stereo_tacformer_checkpoint",
]
