"""Contact task isolation and recovery of a saturated visual-action head."""
import torch

from omi_hil_rl.hil.networks import Actor
from omi_hil_rl.training.shapeforge_bc import bc_update_pre_tanh
from omi_hil_rl.training.shapeforge_config import ShapeForgeConfig


def test_new_contact_contract_is_distinct_and_old_serialization_stays_compatible():
    old=ShapeForgeConfig('scene','hash','manifest')
    new=ShapeForgeConfig('scene','hash','manifest',task='sim-contact-insertion-v1')
    assert 'task' not in old.to_dict()
    assert old.replay_contract()['contacts_enabled'] is False
    assert new.replay_contract()['contacts_enabled'] is True
    assert old.replay_contract()['observations']==new.replay_contract()['observations']
    assert old.replay_contract()['reward_contract']!=new.replay_contract()['reward_contract']
    assert old.replay_contract()['observation_contract']!=new.replay_contract()['observation_contract']


def test_pre_tanh_bc_can_recover_a_saturated_axis():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    actor=Actor({'encoder':'synthetic-test'}).eval().requires_grad_(False)
    bias=actor.head[-1].bias
    bias.requires_grad_(True)
    with torch.no_grad():bias[2]=-12.
    obs={'state':torch.zeros(1,10,14),'tactile':torch.zeros(1,10,10,16,24)}
    target=torch.zeros(1,6);target[0,2]=-.5
    before=actor.sample(obs,True)[0][0,2].item()
    assert before<-.999
    optimizer=torch.optim.SGD([bias],lr=1.)
    for _ in range(30):bc_update_pre_tanh(actor,optimizer,obs,target)
    after=actor.sample(obs,True)[0][0,2].item()
    assert abs(after+.5)<.01
