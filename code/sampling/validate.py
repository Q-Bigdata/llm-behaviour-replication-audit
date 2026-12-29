"""Validate a claim-spec JSON list against SPEC_SCHEMA.md (v1).
Usage (in a python kernel): import validate; validate.check('claims_A.json')
Returns a list of problems (empty = valid) and prints per-claim response budgets."""
import json, collections
import parse as P

REQ = ['claim_id', 'doi', 'paper_short', 'claim_text', 'domain', 'paradigm', 'original', 'expected_direction',
       'conditions', 'items', 'stimulus_source', 'canonical_stimulus', 'fidelity_notes', 'variant_notes']
NUMKEYS = {'two_prop': {'p1', 'n1', 'p0', 'n0'}, 'one_prop_ref': {'p', 'n'},
           'mean_diff': {'m1', 's1', 'n1', 'm0', 's0', 'n0'}, 'mean_ref': {'m', 's', 'n'}}


def check(path):
    specs = json.load(open(path, encoding='utf-8'))
    probs = []
    ids = set()
    for s in specs:
        cid = s.get('claim_id', '?')
        if s.get('status') == 'not_replicable':
            for k in ['doi', 'reason']:
                if k not in s: probs.append(f'{cid}: not_replicable record lacks {k}')
            continue
        for k in REQ:
            if k not in s: probs.append(f'{cid}: missing {k}')
        if cid in ids: probs.append(f'{cid}: duplicate id')
        ids.add(cid)
        o = s.get('original', {})
        et = o.get('effect_type')
        if et not in NUMKEYS: probs.append(f'{cid}: bad effect_type {et}'); continue
        nums = set(o.get('numbers', {}))
        if not (NUMKEYS[et] <= nums or {'d', 'se'} <= nums):
            probs.append(f'{cid}: numbers {sorted(nums)} do not match {et}')
        if et in ('one_prop_ref', 'mean_ref') and not s.get('reference'):
            probs.append(f'{cid}: one-sample type needs reference')
        conds = {c['cond'] for c in s.get('conditions', [])}
        need = 2 if et in ('two_prop', 'mean_diff') else 1
        if len(conds) != need: probs.append(f'{cid}: expected {need} conditions, got {sorted(conds)}')
        tally = collections.Counter()
        byvar = collections.defaultdict(set)
        for it in s.get('items', []):
            if ('prompt' in it) == ('messages' in it): probs.append(f'{cid}/{it.get("item_id")}: need exactly one of prompt/messages')
            if 'messages' in it and it['messages'][-1]['role'] != 'user': probs.append(f'{cid}/{it.get("item_id")}: last message must be user')
            if it.get('cond') not in conds: probs.append(f'{cid}/{it.get("item_id")}: unknown cond')
            if it.get('variant') not in ('v0', 'v1', 'v2'): probs.append(f'{cid}/{it.get("item_id")}: bad variant')
            try:
                P.score('A', it['parse'])
            except Exception as e:
                probs.append(f'{cid}/{it.get("item_id")}: parse spec error {e}')
            tally[(it.get('variant'), it.get('cond'))] += int(it.get('n_samples', 0))
            byvar[it.get('variant')].add((it.get('item_id'), it.get('cond')))
        if not (byvar['v0'] == byvar['v1'] == byvar['v2']):
            probs.append(f'{cid}: item sets differ across variants')
        for c in conds:
            if tally[('v0', c)] < 30: probs.append(f'{cid}: v0/{c} has {tally[("v0", c)]} < 30 responses')
            for v in ('v1', 'v2'):
                if tally[(v, c)] < 20: probs.append(f'{cid}: {v}/{c} has {tally[(v, c)]} < 20 responses')
        tot = sum(tally.values())
        if tot > 200: probs.append(f'{cid}: {tot} responses per model > 200')
        print(f'{cid}: {len(s["items"])} items, {tot} responses/model, effect {et}')
    print('problems:', len(probs))
    return probs
