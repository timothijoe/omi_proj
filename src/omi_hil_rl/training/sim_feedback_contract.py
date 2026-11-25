"""Explicit opt-in for simulated rule feedback; never relabel it as human data."""
def supported_rule_simulation(contract):
    config=contract.get('config',{})
    if config.get('transport')=='mujoco':return True
    return (config.get('transport')=='isaac' and config.get('rule_feedback') is True
        and contract.get('observation_contract')=='shapeforge-isaac-dualrgb-fisheye-roi-v1'
        and contract.get('action_semantics')=='accepted_command'
        and contract.get('accepted_action_sources')==['policy','scripted_intervention'])
