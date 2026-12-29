"""Cross-provider sampler (Amendment 2). Reads API keys from the environment only; never writes them.
Usage: python -I sampler_xp.py CLAIMS_JSON OUT_DIR MODEL [MODEL ...]
Resumable: keys already answered (or failed 3 times) are skipped. One JSONL per model.
"""
import concurrent.futures as cf, datetime, hashlib, json, os, random, sys, threading, time
import requests

CLAIMS, OUT = sys.argv[1], sys.argv[2]
MODELS = sys.argv[3:]
CFG = {
    'gpt-6.2-sol': dict(provider='openai', reasoning='low'),
    'gpt-6.1-terra': dict(provider='openai', reasoning='none'),
    'gpt-6-luna': dict(provider='openai', reasoning='none'),
    'gemini-4-neon': dict(provider='google', reasoning='low'),
    'gemini-4-hydrogen': dict(provider='google', reasoning='low'),
}
MAX_ATTEMPTS, WORKERS = 3, int(os.environ.get('XP_WORKERS', '12'))
OA, GM = os.environ.get('OPENAI_API_KEY'), os.environ.get('GEMINI_API_KEY')
lock = threading.Lock()


def key(model, cid, it, k):
    return hashlib.sha256(f"xprov|{model}|{cid}|{it['item_id']}|{it['variant']}|{it['cond']}|{k}".encode()).hexdigest()


def cap(m, it):
    if CFG[m]['reasoning'] != 'none':
        return 4096
    return 256 if (it['parse']['type'] == 'keyword' or it.get('max_tokens_format') == 'free_sentence') else 64


def msgs(it):
    if 'messages' in it and it['messages']:
        return it['messages']
    return [{'role': 'user', 'content': it['prompt']}]


def call_openai(m, it, mt):
    body = {'model': m, 'temperature': 1.0, 'max_output_tokens': mt, 'store': False,
            'reasoning': {'effort': CFG[m]['reasoning']},
            'input': [{'role': x['role'], 'content': x['content'] if isinstance(x['content'], str) else json.dumps(x['content'])} for x in msgs(it)]}
    if it.get('system'):
        body['instructions'] = it['system']
    r = requests.post('https://api.openai.com/v1/responses', headers={'Authorization': f'Bearer {OA}'}, json=body, timeout=300)
    if r.status_code == 429 or r.status_code >= 500:
        return None, f'retryable {r.status_code}'
    j = r.json()
    if r.status_code != 200:
        return dict(error=f"http {r.status_code}: {j.get('error', {}).get('message', '')[:300]}"), None
    text, refusal = '', False
    for o in j.get('output', []):
        if o.get('type') == 'message':
            for c in o.get('content', []):
                if c.get('type') == 'refusal':
                    refusal = True
                text += c.get('text', '') or ''
    u = j.get('usage') or {}
    stop = 'refusal' if refusal else ('max_tokens' if (j.get('status') == 'incomplete' and (j.get('incomplete_details') or {}).get('reason') == 'max_output_tokens') else j.get('status'))
    if (j.get('incomplete_details') or {}).get('reason') == 'content_filter':
        return dict(error='provider_stop: content_filter', stop_reason='content_filter', served_model=j.get('model')), None
    return dict(text=text, stop_reason=stop, served_model=j.get('model'), in_tok=u.get('input_tokens'), out_tok=u.get('output_tokens'),
                reasoning_tok=(u.get('output_tokens_details') or {}).get('reasoning_tokens'), error=None), None


def call_google(m, it, mt):
    contents = [{'role': 'model' if x['role'] == 'assistant' else 'user', 'parts': [{'text': x['content'] if isinstance(x['content'], str) else json.dumps(x['content'])}]} for x in msgs(it)]
    body = {'contents': contents, 'generationConfig': {'temperature': 1.0, 'maxOutputTokens': mt, 'thinkingConfig': {'thinkingLevel': CFG[m]['reasoning']}}}
    if it.get('system'):
        body['systemInstruction'] = {'parts': [{'text': it['system']}]}
    r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent', headers={'x-goog-api-key': GM}, json=body, timeout=300)
    if r.status_code == 429 or r.status_code >= 500:
        return None, f'retryable {r.status_code}'
    j = r.json()
    if r.status_code != 200:
        return dict(error=f"http {r.status_code}: {str(j.get('error', {}).get('message', ''))[:300]}"), None
    u = j.get('usageMetadata') or {}
    pf = j.get('promptFeedback') or {}
    if pf.get('blockReason'):
        return dict(error=f"provider_stop: prompt {pf['blockReason']}", stop_reason='safety', served_model=j.get('modelVersion')), None
    c = (j.get('candidates') or [{}])[0]
    fr = c.get('finishReason')
    text = ''.join(p.get('text', '') for p in (c.get('content') or {}).get('parts', []) if not p.get('thought'))
    if fr in ('SAFETY', 'PROHIBITED_CONTENT', 'BLOCKLIST', 'SPII', 'RECITATION'):
        return dict(error=f'provider_stop: {fr}', stop_reason=fr.lower(), served_model=j.get('modelVersion')), None
    return dict(text=text, stop_reason='max_tokens' if fr == 'MAX_TOKENS' else (fr or '').lower(), served_model=j.get('modelVersion'),
                in_tok=u.get('promptTokenCount'), out_tok=u.get('candidatesTokenCount'), reasoning_tok=u.get('thoughtsTokenCount'), error=None), None


def one(m, cid, it, k):
    fn = call_openai if CFG[m]['provider'] == 'openai' else call_google
    mt = cap(m, it)
    for back in range(12):
        try:
            res, retry = fn(m, it, mt)
        except requests.RequestException as e:
            res, retry = None, f'transport {type(e).__name__}'
        if res is not None:
            if not res.get('error') and not (res.get('text') or '').strip() and res.get('stop_reason') == 'max_tokens' and mt < 8192:
                mt = 8192; res['_retried'] = True
                continue
            return res
        time.sleep(min(60, 2 ** back + random.random()))
    return dict(error=f'gave up: {retry}')


def main():
    claims = [c for c in json.load(open(CLAIMS, encoding='utf-8')) if c.get('status') != 'not_replicable' and c.get('items')]
    os.makedirs(OUT, exist_ok=True)
    for m in MODELS:
        tasks = [(m, c['claim_id'], it, k) for c in claims for it in c['items'] for k in range(int(it['n_samples']))]
        random.Random(20261018).shuffle(tasks)
        path = os.path.join(OUT, f'raw_xprov_{m}.jsonl')
        ok, att = set(), {}
        if os.path.exists(path):
            for ln in open(path, encoding='utf-8'):
                r = json.loads(ln); att[r['key']] = att.get(r['key'], 0) + 1
                if r.get('error') is None or str(r.get('error')).startswith('provider_stop'):
                    ok.add(r['key'])
        todo = [t for t in tasks if key(*t) not in ok and att.get(key(*t), 0) < MAX_ATTEMPTS]
        print(f'{m}: total {len(tasks)} done {len(ok)} to run {len(todo)}', flush=True)
        t0, n = time.time(), 0
        with cf.ThreadPoolExecutor(WORKERS) as ex, open(path, 'a', encoding='utf-8') as fh:
            futs = {ex.submit(one, *t): t for t in todo}
            for f in cf.as_completed(futs):
                mm, cid, it, k = futs[f]
                r = f.result()
                rec = {'key': key(mm, cid, it, k), 'arm': 'xprov', 'model': mm, 'claim_id': cid, 'item_id': it['item_id'], 'variant': it['variant'],
                       'cond': it['cond'], 'k': k, 'text': r.get('text'), 'stop_reason': r.get('stop_reason'),
                       'has_thinking': bool(r.get('reasoning_tok')), 'reasoning_tok': r.get('reasoning_tok'), 'retried_8192': bool(r.get('_retried')),
                       'in_tok': r.get('in_tok'), 'out_tok': r.get('out_tok'), 'served_model': r.get('served_model'), 'error': r.get('error'),
                       'ts': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                n += 1
                if n % 250 == 0:
                    print(f'{m}: {n}/{len(todo)} in {time.time() - t0:.0f}s', flush=True)
        print(f'{m}: finished {n} in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
