import json,hashlib
from pathlib import Path

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def measurement_sources(lane):
    lane=Path(lane)
    files=[lane/'src/expert_agent/core/config.py',Path(__file__).with_name('existing_rule_grading.py')]
    for folder in ('src/expert_agent/vision','src/expert_agent/schemas'):
        files.extend((lane/folder).rglob('*.py'))
    return {str(p.relative_to(lane)):sha(p) for p in sorted(set(files))}
