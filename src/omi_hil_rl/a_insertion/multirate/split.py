"""Prepare an episode/grasp-disjoint human BC split; policy prefixes require explicit review."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import SCHEMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--held-grasp', type=int, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dataset = json.loads((args.data/'dataset.json').read_text())
    if dataset['schema'] != SCHEMA:
        raise ValueError('incompatible observation layout')
    held = set(args.held_grasp)
    if not held <= {r['grasp'] for r in dataset['episodes']}:
        raise ValueError('requested grasp absent from dataset')
    groups = {'training': {}, 'held': {}}
    for record in dataset['episodes']:
        eid = record['id']
        with np.load(args.data/(eid+'.npz'), allow_pickle=False) as z:
            pure = z['human'] & z['receipt_ok'] & bool(z['success'])
        split = 'held' if record['grasp'] in held else 'training'
        groups[split][eid] = dict(grasp=record['grasp'], phases=np.where(pure, 'human', '').tolist())
    if any(not any(any(row['phases']) for row in group.values()) for group in groups.values()):
        raise ValueError('both splits need successful, receiver-supported human samples')
    with args.output.open('x') as f:
        json.dump(groups, f, indent=2)


if __name__ == '__main__':
    main()
