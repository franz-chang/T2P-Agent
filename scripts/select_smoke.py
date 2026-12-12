import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t2p.protocol import Feed, make_replay_case, read_json, read_rows, valid_state, write_json, write_rows
from t2p.prior import PriorPredictor, sequence_fingerprint

base = Path('/data/modelscope_staff_xiaobo_jin/T2P-Agent')
work = base / 'v2_smoke200'
users = read_json(work / 'data/replay_sequences.json')
items = read_json(work / 'data/items.json')
old = {r['case_id']: r for r in read_rows(base / 'pilots/replay_20k.jsonl')}
refs = [(u, t) for u, s in users.items() for t in range(1, len(s))]
random.Random(42).shuffle(refs)
prior = PriorPredictor(work / 'prior/m1_gru.pt')
rows = []
for user, t in refs:
    key = hashlib.sha256((user + ':' + str(t)).encode()).hexdigest()[:16]
    previous = old.get(key)
    if previous is None or previous.get('teacher_status') != 'complete':
        continue
    seq = users[user]
    if previous['objective_state']['history_items'] != seq[:t] or previous['behavior_label']['next_item'] != seq[t]:
        continue
    feed = Feed(seq[:t], prior, items)
    case = make_replay_case(feed, user, t, lambda: seq[t])
    state = previous.get('subjective_state')
    # State evidence IDs may refer to different cards in the newly frozen page.
    # Preserve only states whose cited pages are identical.
    if (previous['objective_state']['page_context']['visible_items'] == case['objective_state']['page_context']['visible_items']
            and state and valid_state(state, case['objective_state'])):
        case['subjective_state'] = state
    rows.append(case)
    if len(rows) == 200:
        break
if len(rows) != 200:
    raise ValueError(f'Only {len(rows)} provenance-matched samples')
out = work / 'replay'
write_rows(out / 'replay.jsonl', rows)
write_rows(out / 'reflections.jsonl', [])
write_rows(out / 'teacher_failures.jsonl', [])
fingerprint = hashlib.sha256((work / 'prior/m1_gru.pt').read_bytes()).hexdigest()
manifest = {'protocol': 't2p-v2', 'stage': 'replay', 'replay': len(rows),
            'state': sum(r['subjective_state'] is not None for r in rows),
            'action': sum(r['action'] is not None for r in rows), 'reflection': 0,
            'provenance': {'prior_sha256': fingerprint, 'replay_users_and_sequences_sha256': sequence_fingerprint(users)}}
write_json(out / 'manifest.json', manifest)
print(json.dumps(manifest))
