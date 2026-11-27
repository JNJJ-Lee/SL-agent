"""Exact-atom adapters to existing learned proposal algorithms.

These functions create relation hypotheses and exact unions, never edit source
masks or confirm lens identity. No annotation/reference/grade loader is called.
"""
from __future__ import annotations
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import os
import uuid
import sys
import numpy as np
from PIL import Image, ImageDraw
from ..core.llm_client import atomic_json
from ..vision import grouping_learning as base
from ..vision import system_proposal_learning as system
from ..vision.group_relation_measurements import pair_geometry


def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(clean(value),sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def array_sha(value):
    array=np.ascontiguousarray(value)
    header=json.dumps(dict(shape=list(array.shape),dtype=array.dtype.str),sort_keys=True).encode()
    return hashlib.sha256(header+b'\0'+array.tobytes()).hexdigest()


def mask_sha(mask):return array_sha(np.ascontiguousarray(mask,dtype=np.uint8))


def publish_union(path,union):
    """Complete an archive beside its destination before exclusive publication."""
    path=Path(path)
    temporary=path.with_name('.union-'+uuid.uuid4().hex+'.npz')
    try:
        with temporary.open('xb') as stream:
            np.savez_compressed(stream,mask=union)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name=='nt':
            os.rename(temporary,path)  # Windows rename refuses an existing target.
        else:
            os.link(temporary,path)  # Never replace an existing scientific artifact.
    finally:
        temporary.unlink(missing_ok=True)


def load_context(bundle):
    from .evidence import load_context as loader
    return loader(bundle)


def load_models(root):
    """Validate the original reference-blind runtime fingerprint before reuse."""
    root=Path(root)
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    from scripts import infer_system_proposals_20261102 as runtime
    bank=root/'outputs/system_proposal_learning_20261102/run01'
    packaged=Path(__file__).resolve().parents[1]/'models/hybrid_b'
    if not (bank/'model_all_final.json').exists():bank=packaged
    rank_path=bank/'model_all_final.json';binding_path=bank/'runtime_numeric_binding.json'
    rank=json.loads(rank_path.read_text(encoding='utf8'))
    runtime.check_runtime_binding(rank,json.loads(binding_path.read_text(encoding='utf8')),file_sha(rank_path))
    upstream_path=root/'outputs/grouping_learning_20261102/run01/models.json'
    if not upstream_path.exists():upstream_path=packaged/'models.json'
    if file_sha(upstream_path)!=rank['upstream_models_sha256']:raise ValueError('Upstream models changed')
    upstream=json.loads(upstream_path.read_text(encoding='utf8'))['models']
    provenance=dict(upstream_sha256=file_sha(upstream_path),ranker_sha256=file_sha(rank_path),
        runtime_binding_sha256=file_sha(binding_path),scope='historical all-data development models; not OOF or independent validation',
        source_sha256={str(p.relative_to(root)):file_sha(p) for p in (Path(base.__file__),Path(system.__file__),Path(__file__))},
        feature_names=list(system.FEATURE_NAMES),score_meaning='learned proposal priority, not physical probability or ABC')
    return upstream,rank['ranker']['model'],provenance


class AtomEngine:
    def __init__(self,root,bundle,out):
        self.root,self.bundle,self.out=Path(root),bundle,Path(out)
        self.out.mkdir(parents=True,exist_ok=True)
        self.context=load_context(bundle);self.masks=self.context['masks']
        if not self.masks or len(self.masks)>128:raise ValueError('Need 1..128 exact atoms')
        self.models,self.ranker,self.provenance=load_models(self.root)
        self.input_masks={a:mask_sha(m) for a,m in self.masks.items()}
        self.binding=digest(dict(sample_id=bundle['sample_id'],masks=self.input_masks,
            context={k:array_sha(v) for k,v in self.context['arrays'].items()},
            center=clean(self.context['center']),psf=self.context['psf'],models=self.provenance))
        self.nodes={a:base.describe_atom(m,self.context['arrays'],self.context['center'],self.context['psf']) for a,m in self.masks.items()}
        self.pairs={}
        for a,b in combinations(sorted(self.masks),2):
            geometry=pair_geometry(self.masks[a],self.masks[b],psf_fwhm=self.context['psf'],center_xy=self.context['center'],full_support=self.context['full'],analysis_domain=self.context['domain'])
            self.pairs[a,b]=base.describe_pair(self.masks[a],self.masks[b],self.nodes[a],self.nodes[b],self.context['center'],self.context['psf'],geometry)
        ids=sorted(self.masks)
        self.atom_scores=dict(zip(ids,map(float,base.predict(self.models['relevance']['model'],[self.nodes[i] for i in ids]))))
        keys=sorted(self.pairs)
        self.links=dict(zip(keys,map(float,base.predict(self.models['fragments']['model'],[self.pairs[k] for k in keys])))) if keys else {}
        self.images={};self.system_candidates={};self.events=[]
        path=self.out/'registry.json'
        if path.exists():
            saved=json.loads(path.read_text(encoding='utf8'));receipt=saved.pop('sha256',None)
            if receipt!=digest(saved) or saved['binding']!=self.binding:raise ValueError('Candidate registry binding/hash mismatch')
            self.images=saved['images'];self.system_candidates=saved['systems'];self.events=saved['events']
            for row in self.images.values():
                if not set(row['atoms'])<=set(self.masks):raise ValueError('Registry atom drift')
                if file_sha(row['mask_path'])!=row['mask_file_sha256']:raise ValueError('Candidate union changed')
        else:
            generated=base.propose(ids,self.links,self.models['fragments']['cut'])
            for members in generated['candidates']:self._register_image(members,'existing_grouping_learning.propose')
            self.events.append(dict(operation='initialize',generated_count=len(self.images),input_atom_count=len(ids)))
            self._save()

    def _save(self):
        body=clean(dict(schema='autonomous_exact_atom_registry_v1',sample_id=self.bundle['sample_id'],binding=self.binding,
            provenance=self.provenance,images=self.images,systems=self.system_candidates,events=self.events))
        body['sha256']=digest(body);atomic_json(self.out/'registry.json',body)

    def _verify_sources(self):
        fresh=load_context(self.bundle)
        if {a:mask_sha(m) for a,m in fresh['masks'].items()}!=self.input_masks:raise ValueError('Source masks changed')

    def _members(self,members):
        if not isinstance(members,list) or not members or len(members)>128 or any(not isinstance(v,str) for v in members):raise ValueError('Need nonempty Atom ID list')
        if len(set(members))!=len(members) or not set(members)<=set(self.masks):raise ValueError('Unknown or repeated Atom ID')
        return sorted(members)

    def _register_image(self,members,origin):
        members=self._members(list(members));iid='I_'+digest([self.binding,members])[:16]
        if iid in self.images:
            if origin not in self.images[iid]['origins']:self.images[iid]['origins'].append(origin)
            return self.images[iid]
        union=np.logical_or.reduce([self.masks[a] for a in members]);path=self.out/(iid+'.npz')
        if path.exists():
            # A crash can publish the deterministic artifact before the registry.
            # Recover only exact original-mask content; never overwrite an orphan.
            try:
                with np.load(path,allow_pickle=False) as saved:
                    if set(saved.files)!={'mask'}:raise ValueError('orphan union keys mismatch')
                    actual=saved['mask']
                    if actual.shape!=union.shape or actual.dtype!=union.dtype or not np.array_equal(actual,union):
                        raise ValueError('orphan union content mismatch')
            except (OSError,KeyError,TypeError,ValueError) as exc:
                raise ValueError('Invalid orphan union artifact') from exc
        else:
            publish_union(path,union)
        features=base.describe_atom(union,self.context['arrays'],self.context['center'],self.context['psf'])
        links=[self.links[tuple(sorted((a,b)))] for a,b in combinations(members,2)]
        row=clean(dict(image_id=iid,atoms=members,relation='same_image_hypothesis',origins=[origin],status='proposed',
            content_sha256=mask_sha(union),mask_path=str(path.resolve()),mask_file_sha256=file_sha(path),pixels=int(union.sum()),
            features=features,feature_names=list(base.ATOM_NAMES),centroid=np.argwhere(union)[:,::-1].mean(axis=0)/self.context['psf'],
            mean_fragment_score=float(np.mean(links)) if links else None,minimum_fragment_score=min(links) if links else None,
            atom_mask_hashes={a:self.input_masks[a] for a in members},geometry_modified=False,
            support_semantics='exact union of original masks; gaps not filled',uncertainty=['Membership is a hypothesis, not physical image confirmation']))
        self.images[iid]=row;return row

    def _picture(self,rows,stem):
        raw=np.asarray(self.context['arrays']['data'],float);scale=max(float(np.nanmedian(self.context['arrays']['rms'])),1e-12)
        grey=np.uint8(np.clip((np.arcsinh(raw/scale)/4+.5)/2.5,0,1)*255)
        rgb=np.stack([grey]*3,axis=-1)
        colors=((255,80,80),(80,230,120),(80,150,255),(240,200,60),(210,90,240),(50,230,240))
        for n,row in enumerate(rows):
            mask=np.logical_or.reduce([self.masks[a] for a in row['atoms']]);rgb[mask]=(.4*rgb[mask]+.6*np.array(colors[n%len(colors)])).astype(np.uint8)
        image=Image.fromarray(np.flipud(rgb)).resize((600,600),Image.Resampling.NEAREST)
        canvas=Image.new('RGB',(600,600+22*len(rows)),(20,20,20));canvas.paste(image,(0,0));draw=ImageDraw.Draw(canvas)
        for n,row in enumerate(rows):draw.text((6,603+n*22),row['image_id']+' = '+','.join(row['atoms']),fill=colors[n%len(colors)])
        path=self.out/(stem+'.png');canvas.save(path)
        return dict(image_type='candidate_union',status='available',png_path=str(path.resolve()),sha256=file_sha(path),metadata=dict(sample_id=self.bundle['sample_id'],native_origin='lower-left',coordinate='native xy, array[y,x]',display='nearest resize; legend outside science image',not_independent_evidence=True))

    def _public_image(self,row):
        return {k:v for k,v in row.items() if k not in {'mask_path','centroid'}}

    def query(self):
        self._verify_sources()
        return dict(status='completed',sample_id=self.bundle['sample_id'],atom_ids=sorted(self.masks),
            images=[self._public_image(r) for r in self.images.values()],image_count=len(self.images),
            system_count=len(self.system_candidates),system_candidates=list(self.system_candidates.values())[:20],
            system_details_available_by_id=True,provenance=self.provenance,
            score_meaning='proposal priority, not physical lens probability',source_masks_modified=False)

    def stitch(self,groups):
        if not isinstance(groups,list) or not 1<=len(groups)<=16:raise ValueError('Need 1..16 competing atom groups')
        checked=[self._members(g) for g in groups];self._verify_sources()
        rows=[self._register_image(g,'llm_atom_group') for g in checked]
        event=dict(operation='stitch',groups=checked,image_ids=[r['image_id'] for r in rows],exact_masks_used=True,geometry_modified=False)
        self.events.append(event);self._save()
        picture=self._picture(rows,'stitch_'+digest(event)[:16])
        return dict(status='completed',images=rows,image=picture,operation=event,provenance=self.provenance,
            feature_units='PSF widths, degrees, nominal diagonal-noise SNR or dimensionless; see feature_names',
            not_independent_evidence=True,scores_are_physical_probabilities=False)

    def _system_row(self,scene,state):
        members=[scene.images[i] for i in state];ids=sorted('I_'+digest([self.binding,list(g)])[:16] for g in members)
        sid='H_'+digest([self.binding,ids])[:16];features=scene.features([state])[0]
        row=clean(dict(system_id=sid,image_ids=ids,image_atoms=[list(g) for g in members],features=features,
            feature_names=list(system.FEATURE_NAMES),ranking_score=float(scene.scorer(self.ranker)([state])[0]),
            physical_lens_confirmed=False,status='proposed',source_partitions='unresolved; no forced same-source conclusion'))
        self.system_candidates[sid]=row;return row

    def _system_scene(self, rows):
        info = [dict(members=row['atoms'], features=row['features'], centroid=row['centroid'], area=row['pixels'])
                for row in rows]
        return system.SystemScene(info, self.context['center'] / self.context['psf'], self.atom_scores,
                                  self.links, self.pairs, self.models['system_pairs']['model'])

    def systems(self,image_ids,generate=True,width=4):
        if not isinstance(image_ids,list) or not 1<=len(image_ids)<=16 or len(image_ids)!=len(set(image_ids)) or any(i not in self.images for i in image_ids):raise ValueError('Need 1..16 distinct registered Image Candidate IDs')
        if type(generate) is not bool or type(width) is not int or not 1<=width<=16:raise ValueError('Bounded system search parameters required')
        self._verify_sources();rows=[self.images[i] for i in sorted(image_ids)]
        usage={}
        for row in rows:
            for atom in row['atoms']:
                usage.setdefault(atom,[]).append(row['image_id'])
        overlap={atom:images for atom,images in sorted(usage.items()) if len(images)>1}
        if overlap and not generate:raise ValueError('Exact system image atoms overlap; use generate=true to compare alternatives')
        scene=self._system_scene(rows)
        exact=tuple(range(len(rows)));states=set() if overlap else {exact};search=None
        if generate:
            search=system.bounded_search(list(range(len(rows))),scene.support_bits,scene.scorer(self.ranker),width=width)
            states.update(search.pop('candidates'))
        requested=self._system_row(scene,exact) if not overlap else None
        candidates=[self._system_row(scene,state) for state in sorted(states)]
        candidates.sort(key=lambda r:(-r['ranking_score'],r['system_id']))
        partition_control = None
        if generate and 2 <= len(usage) <= 16 and any(len(row['atoms']) > 1 for row in rows):
            singletons = [self._register_image([atom], 'same_scope_partition_control') for atom in sorted(usage)]
            control = self._system_row(self._system_scene(singletons), tuple(range(len(singletons))))
            ranked = any(row['system_id'] == control['system_id'] for row in candidates)
            partition_control = dict(candidate=control, ranked_with_generated_candidates=ranked,
                                     basis='same atoms with each atom treated as a separate image hypothesis',
                                     limitations='Competing partition for inspection. It may fragment one image and does not establish source identity.')
        self.events.append(dict(operation='systems',image_ids=sorted(image_ids),requested_system_id=requested['system_id'] if requested else None,
                                overlapping_pool_atoms=overlap,generate=generate,width=width,search=search,
                                partition_control_system_id=partition_control['candidate']['system_id'] if partition_control else None))
        self._save()
        pictured=requested or candidates[0]
        return dict(status='completed',requested_candidate=requested,candidates=candidates,search=search,
            overlapping_pool_atoms=overlap, full_input_status='overlap_alternatives_only' if overlap else 'computed',
            pictured_system_id=pictured['system_id'], same_scope_partition_control=partition_control,
            feature_units='Feature names encode degrees, PSF-normalized distances and nominal SNR; shape/learned score dimensionless',
            provenance=self.provenance,scores_are_physical_probabilities=False,ABC_executed=False,
            image=self._picture([self.images[image_id] for image_id in pictured['image_ids']], 'system_'+pictured['system_id']))

    def detail(self,candidate_id):
        self._verify_sources()
        if candidate_id in self.images:return {**self.images[candidate_id], 'provenance':self.provenance}
        if candidate_id in self.system_candidates:return {**self.system_candidates[candidate_id], 'provenance':self.provenance}
        raise ValueError('Unknown candidate ID')



