"""Immutable content-addressed numerical measurement blocks, no grade inputs."""
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def digest(value):return hashlib.sha256(canonical(value).encode('utf8')).hexdigest()


def _no_grades(value):
    forbidden={'expert_grade','catalogue_grade','reference_grade','reference_grade_for_sampling_only','expert_score',
        'predicted_grade','published_grade','vote_category','grading_thresholds','ABC_thresholds','final_grade'}
    if isinstance(value,dict):
        if set(value)&forbidden:raise ValueError('Judgement/target fields forbidden in measurement cache')
        for child in value.values():_no_grades(child)
    elif isinstance(value,list):
        for child in value:_no_grades(child)


class MeasurementCache:
    def __init__(self,root):
        self.root=Path(root).resolve();self.counts=dict(computed=0,hits=0)

    def block_path(self,family,key):
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',family) or not re.fullmatch(r'[a-f0-9]{64}',key):raise ValueError('Invalid cache address')
        return self.root/family/(key+'.json')

    def get_or_compute(self,family,binding,compute,*,reuse_only=False):
        _no_grades(binding);binding=json.loads(canonical(binding));key=digest(dict(schema='measurement_block_v1',family=family,binding=binding));path=self.block_path(family,key)
        def load():
            record=json.loads(path.read_text(encoding='utf8'))
            if record['key']!=key or record['binding']!=binding or record['family']!=family or digest(record['payload'])!=record['payload_sha256']:
                raise ValueError('Measurement cache binding/payload corruption')
            _no_grades(record['payload']);return record
        if path.exists():
            result=load();self.counts['hits']+=1;return result
        if reuse_only:raise ValueError('Missing measurement block in reuse-only mode: '+family)
        payload=compute();_no_grades(payload)
        record=dict(schema='measurement_block_v1',key=key,family=family,binding=binding,payload=payload,payload_sha256=digest(payload))
        encoded=json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
        path.parent.mkdir(parents=True,exist_ok=True);temporary=path.parent/(key+'.'+uuid.uuid4().hex+'.tmp')
        try:
            with temporary.open('x',encoding='utf8') as stream:
                stream.write(encoded);stream.flush();os.fsync(stream.fileno())
            lock=path.with_suffix('.lock')
            # Exclusive publisher lock + atomic replace works on restricted
            # Windows volumes where creating a hard link is not permitted.
            try:descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            except FileExistsError:raise ValueError('Measurement block publication already in progress')
            try:
                if path.exists():
                    existing=load()
                    if existing['payload_sha256']!=record['payload_sha256']:raise ValueError('Nondeterministic measurement for one immutable binding')
                    self.counts['hits']+=1;return existing
                os.replace(temporary,path)
            finally:
                os.close(descriptor);lock.unlink(missing_ok=True)
        finally:
            temporary.unlink(missing_ok=True)
        self.counts['computed']+=1;return record

    def statistics(self):return dict(self.counts)
