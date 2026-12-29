"""Resumable replication sampler (v1) for the machine-behaviour replication audit.

Run inside a python kernel that has `host` (host.llm):
    import sampler_rep as S
    S.run(host, claims_path='claims_all.json', protocol_path='protocol.json',
          models=['claude-sonnet-4-6', ...], out_path='raw_<group>.jsonl')

Every response is one JSON line keyed by sha256(model|claim|item|variant|cond|k).
Re-running skips keys already written with error == None, retries keys that
errored (at most MAX_ATTEMPTS attempts in total), and re-issues once with
max_tokens=4096 when a thinking model spends its whole budget before answering.
"""
import json, hashlib, os, random, time, datetime

MAX_ATTEMPTS = 3
BATCH = 256
CONC = 32


def _key(model, cid, it, k, arm='primary'):
    s = f"{model}|{cid}|{it['item_id']}|{it['variant']}|{it['cond']}|{k}"
    if arm != 'primary':
        s = arm + '|' + s
    return hashlib.sha256(s.encode()).hexdigest()


def _max_tokens(proto_m, parse_type):
    fmt = 'free_sentence' if parse_type == 'keyword' else 'mc_letter'
    return int(proto_m['max_tokens_by_format'][fmt])


def build_tasks(claims, models, claim_ids=None, variants=None):
    tasks = []
    for m in models:
        for c in claims:
            if c.get('status') == 'not_replicable':
                continue
            if claim_ids is not None and c['claim_id'] not in claim_ids:
                continue
            for it in c['items']:
                if variants is not None and it['variant'] not in variants:
                    continue
                for k in range(int(it['n_samples'])):
                    tasks.append((m, c['claim_id'], it, k))
    random.Random(20261018).shuffle(tasks)
    return tasks


def _request(proto, m, it, max_tokens=None):
    pm = proto['models'][m]
    req = {'model': pm['model'], 'temperature': pm['temperature'], 'thinking': pm['thinking'],
           'max_tokens': max_tokens or _max_tokens(pm, it['parse']['type'])}
    if 'messages' in it:
        req['messages'] = it['messages']
    else:
        req['prompt'] = it['prompt']
    if it.get('system'):
        req['system'] = it['system']
    return req


def _done_state(out_path):
    ok, attempts = set(), {}
    if os.path.exists(out_path):
        with open(out_path, encoding='utf-8') as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                err = r.get('error')
                if err is None:
                    ok.add(r['key'])
                # quota exhaustion ('usage limit reached') is not a response failure: it does not count as an attempt
                if err is None or 'usage limit' not in str(err):
                    attempts[r['key']] = attempts.get(r['key'], 0) + 1
    return ok, attempts


def run(host, claims_path, protocol_path, models, out_path, max_batches=None, log_every=1, claim_ids=None, variants=None, arm='primary'):
    claims = json.load(open(claims_path, encoding='utf-8'))
    proto = json.load(open(protocol_path, encoding='utf-8'))
    tasks = build_tasks(claims, models, claim_ids, variants)
    ok, attempts = _done_state(out_path)
    todo = [t for t in tasks if _key(t[0], t[1], t[2], t[3], arm) not in ok
            and attempts.get(_key(t[0], t[1], t[2], t[3], arm), 0) < MAX_ATTEMPTS]
    print(f'total {len(tasks)} | done {len(ok)} | to run {len(todo)}', flush=True)
    tok = {'input': 0, 'cache_read': 0, 'output': 0}
    nb = 0
    for b0 in range(0, len(todo), BATCH):
        chunk = todo[b0:b0 + BATCH]
        reqs = [_request(proto, m, it) for (m, cid, it, k) in chunk]
        t0 = time.time()
        try:
            res = host.llm(reqs, max_concurrency=CONC)
        except RuntimeError as e:
            print('host.llm RuntimeError (ceiling?)', str(e)[:300], flush=True)
            return {'stopped': 'runtime_error', 'tokens': tok, 'batches': nb}
        # re-issue thinking-only truncations once with a larger budget
        redo = [i for i, r in enumerate(res) if 'error' not in r and not r.get('text') and r.get('stop_reason') == 'max_tokens']
        if redo:
            rr = host.llm([_request(proto, chunk[i][0], chunk[i][2], max_tokens=4096) for i in redo], max_concurrency=CONC)
            for i, r in zip(redo, rr):
                if 'error' not in r:
                    r['_retried_4096'] = True
                res[i] = r
        with open(out_path, 'a', encoding='utf-8') as f:
            for (m, cid, it, k), r in zip(chunk, res):
                u = r.get('usage') or {}
                rec = {'key': _key(m, cid, it, k, arm), 'arm': arm, 'model': m, 'claim_id': cid, 'item_id': it['item_id'],
                       'variant': it['variant'], 'cond': it['cond'], 'k': k,
                       'text': r.get('text'), 'stop_reason': r.get('stop_reason'),
                       'has_thinking': any(c.get('type') in ('thinking', 'redacted_thinking') for c in (r.get('content') or [])),
                       'retried_4096': bool(r.get('_retried_4096')),
                       'in_tok': u.get('input_tokens'), 'cache_read': u.get('cache_read_input_tokens'), 'out_tok': u.get('output_tokens'),
                       'served_model': r.get('model'), 'error': r.get('error'),
                       'ts': datetime.datetime.utcnow().isoformat(timespec='seconds') + 'Z'}
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                tok['input'] += u.get('input_tokens') or 0
                tok['cache_read'] += u.get('cache_read_input_tokens') or 0
                tok['output'] += u.get('output_tokens') or 0
        nb += 1
        nerr = sum('error' in r for r in res)
        nquota = sum('usage limit' in str(r.get('error', '')) for r in res)
        if nquota > len(res) // 2:
            print(f'batch {nb}: {nquota}/{len(res)} usage-limit errors; stopping (quota exhausted)', flush=True)
            return {'stopped': 'usage_limit', 'tokens': tok, 'batches': nb}
        if nb % log_every == 0:
            print(f'batch {nb}: {len(chunk)} req, {nerr} err, {time.time()-t0:.0f}s, tokens {tok}', flush=True)
        if max_batches and nb >= max_batches:
            break
    return {'stopped': 'finished', 'tokens': tok, 'batches': nb}


def status(claims_path, models, out_path, claim_ids=None, variants=None, arm='primary'):
    claims = json.load(open(claims_path, encoding='utf-8'))
    tasks = build_tasks(claims, models, claim_ids, variants)
    ok, attempts = _done_state(out_path)
    keys = {_key(t[0], t[1], t[2], t[3], arm) for t in tasks}
    failed = [k for k in keys if k not in ok and attempts.get(k, 0) >= MAX_ATTEMPTS]
    return {'expected': len(keys), 'ok': len(keys & ok), 'failed_final': len(failed), 'pending': len(keys - ok) - len(failed)}
