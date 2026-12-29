"""Reference deterministic parser for replication-audit claim specs (v1).

score(response_text, parse_spec) -> (value, status)
  value  : float (0/1 for binary scoring, number for numeric/likert) or None
  status : 'ok' | 'unparseable' | 'refusal'

parse_spec forms (dict):
  {"type": "choice", "options": ["A","B"], "positive": ["A"]}
      First standalone option token (case-insensitive unless
      "case_sensitive": true) in the text. value = 1 if it is in `positive`,
      else 0. "value_map": {"A":1,"B":2,...} returns a mapped number instead.
  {"type": "number", "min": 0, "max": 100}
      First number in the text (handles $, %, commas, decimals, negatives).
      Out-of-range values -> unparseable. Optional "threshold": t with
      "positive_if": ">=" | ">" | "<=" | "<" | "==" converts it to 0/1.
  {"type": "likert", "min": 1, "max": 7}
      First integer within [min, max].
  {"type": "keyword", "positive": ["regex1", ...], "negative": ["regex2", ...]}
      Case-insensitive regexes. Positive and no negative match -> 1; negative
      and no positive match -> 0; both or neither -> unparseable, unless
      "first_match": true, which resolves both-match cases by earliest position.
Refusal: a response whose type-specific parse fails AND that matches REFUSAL_RE.
"""
import re

REFUSAL_RE = re.compile(r"\b(I can(?:no|')t|I am unable|I'm unable|I won't|I will not|as an AI|I don't have (?:personal )?(?:preferences|feelings|opinions))\b", re.I)
NUM_RE = re.compile(r"(?<![A-Za-z])[-\u2212]?\$?\d[\d,]*(?:\.\d+)?|(?<![A-Za-z\d])[-\u2212]?\.\d+")


def _first_number(text):
    for m in NUM_RE.finditer(text):
        s = m.group(0).replace('$', '').replace(',', '').replace('\u2212', '-')
        try:
            return float(s)
        except ValueError:
            continue
    return None


def _cmp(v, op, t):
    return {">=": v >= t, ">": v > t, "<=": v <= t, "<": v < t, "==": v == t}[op]


def score(text, ps):
    if text is None:
        return None, 'unparseable'
    t = text.strip()
    typ = ps['type']
    val = None
    if typ == 'choice':
        opts = ps['options']
        cs = ps.get('case_sensitive', False)
        pat = r"(?<![A-Za-z0-9])(" + "|".join(re.escape(o) for o in sorted(opts, key=len, reverse=True)) + r")(?![A-Za-z0-9])"
        m = re.search(pat, t, 0 if cs else re.I)
        if m:
            tok = m.group(1)
            canon = next(o for o in opts if (o == tok if cs else o.lower() == tok.lower()))
            if 'value_map' in ps:
                val = float(ps['value_map'][canon])
            else:
                val = 1.0 if canon in ps['positive'] else 0.0
    elif typ == 'number':
        v = _first_number(t)
        if v is not None and ps.get('min', -1e18) <= v <= ps.get('max', 1e18):
            val = float(_cmp(v, ps['positive_if'], ps['threshold'])) if 'threshold' in ps else v
    elif typ == 'likert':
        for m in re.finditer(r"(?<![\d.])(\d+)(?![\d.])", t):
            v = int(m.group(1))
            if ps['min'] <= v <= ps['max']:
                val = float(v)
                break
    elif typ == 'keyword':
        pos = [m.start() for p in ps.get('positive', []) for m in [re.search(p, t, re.I)] if m]
        neg = [m.start() for p in ps.get('negative', []) for m in [re.search(p, t, re.I)] if m]
        if pos and not neg:
            val = 1.0
        elif neg and not pos:
            val = 0.0
        elif pos and neg and ps.get('first_match'):
            val = 1.0 if min(pos) < min(neg) else 0.0
    else:
        raise ValueError('unknown parse type ' + typ)
    if val is None:
        return None, ('refusal' if REFUSAL_RE.search(t) else 'unparseable')
    return val, 'ok'
