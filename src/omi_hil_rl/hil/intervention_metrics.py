"""Backend-independent intervention accounting over one causal episode.

Ownership returning to the policy is a handback, not proof of recovery or task
success. Callers supply the recorded source and success field names explicitly.
No simulator, ROS, sensor, or privileged-state imports are used here.
"""
from collections import Counter


def summarize_interventions(rows, *, source_key='action_source',
                            success_key='is_success',
                            intervention_sources=('human', 'scripted_intervention'),
                            policy_source='policy'):
    # Keep metadata only, so a streaming HIL reader does not retain full image
    # and tactile observations for every transition in an episode.
    keys = {'episode', 'step', source_key, success_key, 'terminated', 'truncated'}
    rows = [{key: row[key] for key in keys if key in row} for row in rows]
    sources = frozenset(intervention_sources)
    if policy_source in sources:
        raise ValueError('policy source cannot also be an intervention')
    if len({r['episode'] for r in rows if 'episode' in r}) > 1:
        raise ValueError('summarize one episode at a time')
    labels = [r[source_key] for r in rows]
    if any(label not in sources | {policy_source} for label in labels):
        raise ValueError('unknown action source; configure it explicitly')
    if any(r.get('terminated') or r.get('truncated') for r in rows[:-1]):
        raise ValueError('episode contains transitions after its terminal boundary')
    events = []
    index = 0
    while index < len(rows):
        if labels[index] == policy_source:
            index += 1
            continue
        start, label = index, labels[index]
        while index+1 < len(rows) and labels[index+1] == label:
            index += 1
        end = index
        last = rows[end]
        if end+1 < len(rows):
            outcome = 'returned_to_policy' if labels[end+1] == policy_source else 'transferred_to_other_intervention'
        elif last.get('terminated') and last.get(success_key):
            outcome = 'task_success_while_intervening'
        elif last.get('terminated') or last.get('truncated'):
            outcome = 'episode_ended_without_success_or_handback'
        else:
            outcome = 'open'
        events.append(dict(source=label, start_index=start, end_index=end,
            start_step=rows[start].get('step', start), end_step=last.get('step', end),
            steps=end-start+1, starts_episode=start == 0, outcome=outcome))
        index += 1
    counts = Counter(labels)
    return dict(steps=len(rows), source_steps=dict(counts),
        policy_steps=counts[policy_source], intervention_steps=sum(counts[s] for s in sources),
        intervention_events=events, event_outcomes=dict(Counter(e['outcome'] for e in events)),
        initial_events=sum(e['starts_episode'] for e in events),
        noninitial_events=sum(not e['starts_episode'] for e in events),
        episode_complete=bool(rows and (rows[-1].get('terminated') or rows[-1].get('truncated'))),
        episode_success=bool(rows and rows[-1].get('terminated') and rows[-1].get(success_key)),
        handback_is_not_task_success=True)
