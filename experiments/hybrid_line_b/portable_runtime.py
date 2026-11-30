"""Own-computer paths and verified release preview, no author machine state."""
from pathlib import Path
import hashlib,json

EXTENSIONS={'.py','.json','.js','.css','.html','.md'}


def credentials_root(project):return Path(project).resolve()/'.lensagent_llm'


def validate_release_sources(project):
    project=Path(project).resolve();manifest=project/'RELEASE_SOURCE.json'
    if not manifest.is_file():raise ValueError('Release manifest missing; download the complete B branch')
    allfiles=json.loads(manifest.read_text(encoding='utf-8'))['files']
    prefixes=('src/','experiments/','scripts/')
    def relevant(rel):return (rel in ('run_b.py','run_b_ui.py') or rel.startswith(prefixes)) and Path(rel).suffix in EXTENSIONS
    expected={rel:value for rel,value in allfiles.items() if relevant(rel)}
    for rel,value in expected.items():
        p=(project/rel).resolve()
        if not p.is_relative_to(project) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=value:
            raise ValueError('Release source changed: '+rel)
    actual={p.relative_to(project).as_posix() for prefix in ('src','experiments','scripts') for p in (project/prefix).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in EXTENSIONS}
    if actual!={rel for rel in expected if rel not in ('run_b.py','run_b_ui.py')}:
        raise ValueError('Release runtime file set changed; review the modified source before refreshing')
    return True


def initialize_preview(project):
    validate_release_sources(project)
    from .dashboard import publish
    return publish(Path(project).resolve(),approve=True)
