"""Program-owned evidence handles, projected into the existing scientific contract."""
from copy import deepcopy
import hashlib
import json
from expert_agent.autonomous_visual.runtime import public
from expert_agent.autonomous_visual.evidence_refs import IDENTITY_KEYS


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def escape(text):
    return str(text).replace('~','~0').replace('/','~1')


def catalog(evidence_id, result):
    visible = public(result)
    binding = digest([evidence_id, visible])
    entries = []
    seen_objects = set()
    def walk(value, pointer, label):
        if len(entries) >= 512:
            return
        if isinstance(value, dict) and any(isinstance(value.get(k),str) for k in IDENTITY_KEYS):
            identity = digest(value)
            if identity in seen_objects:
                return
            seen_objects.add(identity)
        entries.append(dict(handle='E'+digest([binding,pointer])[:20],
                            label=label or evidence_id, pointer=pointer,
                            value=value if not isinstance(value,(dict,list)) else None))
        if isinstance(value, dict):
            for key, item in value.items():
                if key == 'feature_names':
                    continue
                p=pointer+'/'+escape(key); l=(label+'/'+key) if label else key
                if key == 'features' and isinstance(item,list):
                    names=value.get('feature_names',[])
                    for index, number in enumerate(item):
                        if index<len(names) and names.count(names[index])==1:
                            walk(number,p+'/'+str(index),l+'/'+names[index])
                else:
                    walk(item,p,l)
        elif isinstance(value,list):
            for index,item in enumerate(value):
                if isinstance(item,dict):
                    walk(item,pointer+'/'+str(index),label+'/'+str(index))
    walk(visible,'','')
    return entries


def project(rows, receipts, initial):
    if not isinstance(rows,list) or len(rows)>16:
        raise ValueError('interpretations must be a bounded list')
    directory = {}
    for eid, value in initial.items():
        entry=catalog(eid,value)[0]
        directory[entry['handle']]=(eid,'')
    for eid, receipt in receipts.items():
        if receipt.get('returned_to_model'):
            for entry in catalog(eid,receipt['result']):
                directory[entry['handle']]=(eid,entry['pointer'])
    projected=deepcopy(rows)
    for row in projected:
        if not isinstance(row,dict) or not isinstance(row.get('assessment'),dict):
            raise ValueError('Each interpretation requires assessment')
        links=row['assessment'].get('links')
        if not isinstance(links,list) or not 1<=len(links)<=24:
            raise ValueError('assessment.links requires 1..24 evidence associations')
        converted=[]
        for link in links:
            if not isinstance(link,dict) or set(link) != {'handle','role','claim'}:
                raise ValueError('B-line association requires handle, role, claim only')
            if not isinstance(link['handle'],str) or link['handle'] not in directory:
                raise ValueError('Unknown, changed or unconsumed evidence handle: '+str(link['handle']))
            eid,pointer=directory[link['handle']]
            converted.append(dict(evidence_id=eid,pointer=pointer,role=link['role'],claim=link['claim']))
        row['assessment']['links']=converted
        row['evidence']=list(dict.fromkeys(x['evidence_id'] for x in converted))
    return projected
