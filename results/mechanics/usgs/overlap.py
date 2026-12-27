from pathlib import Path
import csv,json,hashlib
p=Path('/workspace/quake-work')
issuance={i['seq'] for i in csv.DictReader((p/'swarm/expansion/inventory.csv').open())}
raw=(p/'chron/manifest.jsonl').read_bytes()+(p/'recheck_manifest/additions.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='42a8cf93a7471a3331887d155efd4a7413a3576d80fe61ed70c6745738697486'
f=[json.loads(y) for y in raw.splitlines() if b'"path": "raw/oaf/' in y]
t={x['path'].split('/')[2] for x in f}|{x['url'].split('/')[-4] for x in f}
pub={u.split('/')[-4] for l in json.load(open('github.json'))['links'] for u in l['urls'] if u.endswith('forecast.json')}
print(json.dumps(dict(public_ids=sorted(pub),in_tjnewton=sorted(pub&t),in_Indahl=sorted(pub&issuance),outside_both=sorted(pub-(issuance|t))),indent=2))
