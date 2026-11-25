"""Rule ownership for Isaac training; policy-only evaluation bypasses this gate."""
from collections import deque


class Gate:
    def __init__(self):
        self.active = True
        self.age = 0
        self.depths = deque(maxlen=21)

    def choose(self, env, info, proposal):
        if info.get('terminated') or info.get('truncated') or info.get('failed'):
            raise RuntimeError('cannot arbitrate a finished episode')
        staged = bool(env.metadata.get('execution_config', {}).get('recovery_controller'))
        guidance = env.metadata.get('execution_config', {}).get('entry_guidance')
        entering = bool(guidance and not info.get('entry_qualified'))
        self.depths.append(info['insertion_depth_mm'])
        reasons = []
        if info['lateral_error_mm'] > (guidance['lateral_takeover_mm'] if entering else .25):
            reasons.append('lateral')
        if info['alignment_angle_rad'] > (guidance['angle_takeover_rad'] if entering else .004):
            reasons.append('rotation')
        if staged:
            if entering and (self.active or info['insertion_depth_mm'] >= 5.):
                reasons.append('entry_qualification_pending')
            # The task owns phase-dependent force/stall decisions. In particular,
            # a light internal touch must not reintroduce the old 6 N gate.
            if info.get('recovery_required'):
                reasons.append('recovery_required')
            if info.get('recovery_active'):
                reasons.append('recovery_in_progress')
            force_ok = info['contact_force_mean_N'] < info.get('active_mean_force_limit_N', 5.)
        else:
            if info['contact_force_N'] > 6:
                reasons.append('force')
            if len(self.depths) > 20 and abs(self.depths[-1] - self.depths[-20]) < .05 and self.depths[-1] < 51.1:
                reasons.append('stalled')
            force_ok = info['contact_force_N'] < 3
        if reasons and not self.active:
            self.active = True
            self.age = 0
        if (self.active and self.age >= 8 and not reasons and
                info['lateral_error_mm'] < .12 and info['alignment_angle_rad'] < .0015 and force_ok):
            self.active = False
            self.age = 0
        if self.active:
            self.age += 1
            action, detail = env.teacher()
            return action, 'scripted_intervention', dict(reasons=reasons or ['initial_alignment'], teacher=detail)
        return proposal, 'policy', dict(reasons=[], teacher=None)
