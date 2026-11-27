"""Hash-bound exact observed atoms and paged visual evidence; no human answers.

The authoritative geometry is the saved structure_signal_labels array interpreted
by the bound observation parts. PNGs are presentation only. This module never
runs a model, fits foregrounds, reads reviews or changes scientific inputs.
"""
from __future__ import annotations
import colorsys
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ..visual_workflow import evidence as legacy
from ..core.llm_client import atomic_json

PAGE_SIZE = 8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mask_sha(mask):
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _resolve(root, value):
    path = Path(value)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Scientific cache must be inside workspace')
    return path


def _row(root, alias):
    pointer = root / 'outputs/grouping_annotation_20261101/cohort_pointer.json'
    if pointer.exists():
        p = _read(pointer)
        inventory = _resolve(root, p['path'])
        if sha(inventory) != p['sha256']:
            raise ValueError('Inventory pointer hash changed')
    else:
        inventory = root / 'outputs/grouping_annotation_20261101/cohort_v1/inventory.json'
    rows = _read(inventory)['records']
    matches = [r for r in rows if alias in (r['case_id'], r.get('review_id'))]
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous sample')
    # An explicit allowlist prevents grades/templates/reviews reaching this module.
    keys = ('case_id','review_id','observation_path','observation_sha256','arrays_path',
            'arrays_sha256','boundary_digest','atoms')
    return {k:matches[0][k] for k in keys}, inventory


def _source_context(root, row):
    op, ap = (_resolve(root, row[k]) for k in ('observation_path','arrays_path'))
    if sha(op) != row['observation_sha256'] or sha(ap) != row['arrays_sha256']:
        raise ValueError('Observation/array source hash changed')
    obs = _read(op)
    if obs.get('object_id', row['case_id']) != row['case_id']:
        raise ValueError('Observation sample identity mismatch')
    expr = obs['supplementary_diagnostics']['structure_expression']
    if expr['measurement_version_digest'] != row['boundary_digest']:
        raise ValueError('Atom boundary version changed')
    with np.load(ap, allow_pickle=False) as a:
        keys = ('data','rms','residual','model','psf','structure_signal_labels',
                'structure_pixel_mask','structure_pixel_domain')
        arrays = {k:a[k].copy() for k in keys}
    parts = expr['parts']
    ids = [p['id'] for p in parts]
    expected = {a['id']:a for a in row['atoms']}
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError('Observation atom registry mismatch')
    labels = arrays.pop('structure_signal_labels')
    full = arrays.pop('structure_pixel_mask').astype(bool)
    domain = arrays.pop('structure_pixel_domain').astype(bool)
    if full.shape != (300,300) or labels.shape != full.shape or domain.shape != full.shape:
        raise ValueError('Expected native 300x300 science grid')
    masks = {}
    union = np.zeros_like(full)
    for p in parts:
        mask = labels == p['label']
        info = expected[p['id']]
        if not mask.any() or int(mask.sum()) != info['pixels'] or mask_sha(mask) != info['footprint_sha256']:
            raise ValueError('Exact atom pixel/hash mismatch')
        if np.any(mask & union):
            raise ValueError('Overlapping atomic basis')
        masks[p['id']] = mask
        union |= mask
    if not np.array_equal(union, full):
        raise ValueError('Atoms do not exactly cover original support')
    psfs = {p['psf_fwhm_px'] for p in parts}
    if len(psfs) != 1:
        raise ValueError('Inconsistent PSF context')
    psf = float(psfs.pop())
    center = np.asarray(obs['nucleus_xy'],float)
    if not np.isfinite(psf) or psf <= 0 or center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('Invalid captured center/PSF')
    return dict(masks=masks,arrays=arrays,center=center,psf=psf,full=full,domain=domain), op, ap


def _font(size=16):
    for file in ('C:/Windows/Fonts/consola.ttf','C:/Windows/Fonts/arial.ttf'):
        if Path(file).exists():
            return ImageFont.truetype(file,size)
    return ImageFont.load_default()


def _render_pages(bundle, masks, out):
    vis = next(i for i in bundle['images'] if i['image_type']=='VIS')
    base = np.asarray(Image.open(vis['png_path']).convert('RGB')).copy()
    ids = list(masks)
    font = _font()
    for page, start in enumerate(range(0,len(ids),PAGE_SIZE),1):
        subset = ids[start:start+PAGE_SIZE]
        colors = [tuple(int(v*255) for v in colorsys.hsv_to_rgb((i*.61803398875)%1,.75,1)) for i in range(len(subset))]
        for role in ('overlay','standalone'):
            canvas_pixels = base.copy() if role=='overlay' else np.zeros_like(base)
            for atom_id,color in zip(subset,colors):
                # Presentation flip is explicit; persisted masks stay native [y,x].
                support = np.flipud(masks[atom_id])
                rgb = np.asarray(color,np.float64)
                canvas_pixels[support] = ((.35*canvas_pixels[support]+.65*rgb) if role=='overlay' else rgb).astype(np.uint8)
            image=Image.new('RGB',(1000,660),(20,23,30))
            image.paste(Image.fromarray(canvas_pixels).resize((600,600),Image.Resampling.NEAREST),(0,30))
            draw=ImageDraw.Draw(image)
            draw.text((8,6),f'Exact atom {role} | page {page} | native x right, y up',font=font,fill='white')
            for i,(atom_id,color) in enumerate(zip(subset,colors)):
                y,x=np.where(masks[atom_id]);cx,cy=float(x.mean()),float(y.mean())
                draw.text((int(cx*2),int((299-cy)*2)+30),atom_id,font=font,fill=color,stroke_width=1,stroke_fill='black')
                yy=45+i*63
                draw.rectangle((620,yy,640,yy+20),fill=color)
                draw.text((650,yy),atom_id,font=font,fill='white')
                draw.text((650,yy+23),f'{len(x)} px | center {cx:.1f},{cy:.1f}',font=font,fill=(205,210,220))
            draw.text((615,585),'Only listed page atoms are colored.',font=font,fill='white')
            draw.text((615,610),'PNG is not the geometry authority.',font=font,fill='white')
            name=f'atoms_{role}_{page:03d}'
            path=out/(name+'.png');image.save(path)
            bundle['images'].append(legacy._entry(name,path,dict(sample_id=bundle['sample_id'],evidence_role='atom_visualization',atom_ids=subset,legend_in_image=True,page=page,total_pages=(len(ids)+PAGE_SIZE-1)//PAGE_SIZE,native_size_wh=[300,300],pixel_size_wh=[1000,660],native_origin='lower-left',display_mapping='main panel col=2*x; row=30+2*(299-y); right panel legend',source_atoms_sha256=bundle['private_atoms']['sha256'])))
        # Per-atom enlarged context avoids illegible overlapping centroid labels.
        zoom=Image.new('RGB',(960,510),(20,23,30));zd=ImageDraw.Draw(zoom);tiles=[]
        for i,(atom_id,color) in enumerate(zip(subset,colors)):
            yy,xx=np.where(masks[atom_id]);pad=10
            x0,x1=max(0,int(xx.min())-pad),min(300,int(xx.max())+pad+1)
            y0,y1=max(0,int(yy.min())-pad),min(300,int(yy.max())+pad+1)
            patch=base[300-y1:300-y0,x0:x1].copy()
            sel=np.flipud(masks[atom_id][y0:y1,x0:x1])
            patch[sel]=(.25*patch[sel]+.75*np.asarray(color)).astype(np.uint8)
            col,row=i%4,i//4;left,top=col*240,row*255
            panel=Image.fromarray(patch);panel.thumbnail((220,215),Image.Resampling.NEAREST)
            # thumbnail never enlarges; explicitly enlarge with aspect preserved.
            scale=min(220/patch.shape[1],215/patch.shape[0])
            panel=Image.fromarray(patch).resize((max(1,int(patch.shape[1]*scale)),max(1,int(patch.shape[0]*scale))),Image.Resampling.NEAREST)
            zoom.paste(panel,(left,top+27));zd.text((left+4,top+3),atom_id,font=font,fill=color)
            tiles.append(dict(atom_id=atom_id,native_bbox_xyxy=[x0,y0,x1,y1],tile_origin_png_xy=[left,top+27],native_to_tile_scale_xy=[panel.width/(x1-x0),panel.height/(y1-y0)],native_origin='lower-left',png_origin='upper-left',other_atoms_not_colored=True))
        path=out/f'atoms_zoom_{page:03d}.png';zoom.save(path)
        bundle['images'].append(legacy._entry(f'atoms_zoom_{page:03d}',path,dict(sample_id=bundle['sample_id'],evidence_role='atom_visualization',atom_ids=subset,tiles=tiles,legend_in_image=True,pixel_size_wh=[960,510],source_atoms_sha256=bundle['private_atoms']['sha256'],presentation='one labeled enlarged context per atom; only that tile atom colored')))
    return dict(all_atoms_displayed=True,total_atoms=len(ids),page_size=PAGE_SIZE,pages=(len(ids)+PAGE_SIZE-1)//PAGE_SIZE,atom_ids=ids)


def prepare_case(root: Path, alias: str, out: Path, *, include_decomposition: bool = True) -> dict:
    root,out=Path(root).resolve(),Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    row, inventory = _row(root,alias)
    context, op, ap = _source_context(root,row)
    saved = out/'bundle.json'
    if saved.exists():
        prior = _read(saved)
        if not include_decomposition and any(x['image_type'].startswith('M1_') for x in prior['images']):
            raise ValueError('Existing bundle includes forbidden decomposition inputs')
        if prior['sample_id'] != row['case_id'] or prior['atom_bindings']['observation_sha256'] != sha(op) or prior['atom_bindings']['arrays_sha256'] != sha(ap):
            raise ValueError('Existing run bound to different inputs')
        load_context(prior)
        for entry in prior['images']:
            if entry['status']=='available' and sha(entry['png_path'])!=entry['sha256']:
                raise ValueError('Existing PNG hash changed')
        return prior
    # Reuse exact frozen forward if already prepared, otherwise stored prediction.
    override=None
    if include_decomposition:
        candidate=root/'outputs/llm_vision_workflow_20261121/m1_inference'/(row['case_id']+'.npz')
        if candidate.exists() and candidate.with_suffix('.json').exists():override=candidate
    bundle=legacy.prepare_evidence(root,row['case_id'],out/'planes',prediction_override=override,include_decomposition=include_decomposition)
    if bundle['private_cache']['arrays_sha256'] != row['arrays_sha256']:
        raise ValueError('Visual and atom array versions differ')
    atom_path=out/'exact_atoms.npz';ctx_path=out/'exact_context.npz'
    np.savez_compressed(atom_path,**context['masks'])
    np.savez_compressed(ctx_path,**context['arrays'],center=context['center'],psf_fwhm=context['psf'],full=context['full'],domain=context['domain'])
    observed = _read(op)
    recorded_visual = observed.get('supplementary_diagnostics',{}).get('structure_pixel_selection',{})
    visual_provenance = {k:recorded_visual[k] for k in ('policy','model_sha256','model_schema','threshold','context_weight') if k in recorded_visual}
    for image in bundle['images']:
        if image['image_type']=='old_structure' and image['status']=='available':
            image['metadata']['provenance']['recorded_observation_selection'] = visual_provenance
            image['metadata']['provenance']['binding_strength'] = 'observation_record_only; exact checkpoint file not re-certified'
    bundle['schema']='autonomous_visual_evidence_v1'
    bundle['run_id']=str(out.name)
    bundle['created_at_utc']=datetime.now(timezone.utc).isoformat()
    bundle['private_atoms']=dict(path=str(atom_path),sha256=sha(atom_path),sample_id=row['case_id'])
    bundle['private_context']=dict(path=str(ctx_path),sha256=sha(ctx_path),sample_id=row['case_id'])
    bundle['atom_registry']=[]
    labels_by_id={p['id']:p['label'] for p in _read(op)['supplementary_diagnostics']['structure_expression']['parts']}
    for atom_id,mask in context['masks'].items():
        bundle['atom_registry'].append(dict(atom_id=atom_id,mask_key=atom_id,sample_id=row['case_id'],pixels=int(mask.sum()),content_sha256=mask_sha(mask),content_hash_scheme='sha256 contiguous uint8 native [y,x]',shape_hw=[300,300],coordinate='native xy zero-based lower-left; array[y,x]',source_array_key='structure_signal_labels',source_label=labels_by_id[atom_id],source_arrays_sha256=sha(ap),source_observation_sha256=sha(op),boundary_digest=row['boundary_digest'],atomic_basis='sampling_partition',run_id=out.name))
    bundle['atom_bindings']=dict(inventory_sha256=sha(inventory),observation_sha256=sha(op),arrays_sha256=sha(ap),boundary_digest=row['boundary_digest'],source_module_sha256=sha(__file__))
    valid=np.isfinite(context['arrays']['data'])&np.isfinite(context['arrays']['rms'])&(context['arrays']['rms']>0)
    scale=float(np.median(context['arrays']['rms'][valid]))
    for kind,key in (('foreground','model'),('residual','residual')):
        path=out/(kind+'.png')
        value=np.arcsinh(context['arrays'][key]/scale)/4
        legacy._png(value,valid&np.isfinite(value),path,-.5,2)
        bundle['images'].append(legacy._entry(kind,path,dict(sample_id=row['case_id'],pixel_size_wh=[300,300],native_origin='lower-left',png_to_native='x=column;y=299-row',evidence_role='foreground_model' if key=='model' else 'derived_residual',stretch='asinh(array/median_positive_RMS)/4; fixed [-0.5,2]',arrays_sha256=sha(ap),checkpoint='not applicable: saved foreground fit',not_independent_evidence=True)))
    bundle['atom_display']=_render_pages(bundle,context['masks'],out)
    atomic_json(out/'bundle.json',bundle)
    return bundle


def load_context(bundle: dict) -> dict:
    sid=bundle['sample_id']
    for key in ('private_atoms','private_context'):
        binding=bundle[key]
        if binding.get('sample_id') != sid:
            raise ValueError('Atom/context sample identity mismatch')
        if sha(binding['path']) != binding['sha256']:
            raise ValueError('Atom/context archive hash changed')
    with np.load(bundle['private_atoms']['path'],allow_pickle=False) as z:
        rows=bundle['atom_registry']
        ids=[r['atom_id'] for r in rows]
        if len(ids)!=len(set(ids)) or {r['mask_key'] for r in rows}!=set(z.files):
            raise ValueError('Invalid atom registry keys')
        masks={}
        for row in rows:
            mask=z[row['mask_key']].copy()
            if row['sample_id']!=sid or mask.shape!=(300,300) or not np.isin(mask,[0,1]).all() or int(mask.sum())!=row['pixels'] or mask_sha(mask)!=row['content_sha256']:
                raise ValueError('Exact atom content hash/identity mismatch')
            masks[row['atom_id']]=mask.astype(bool)
    with np.load(bundle['private_context']['path'],allow_pickle=False) as z:
        arrays={k:z[k].copy() for k in ('data','rms','residual','model','psf')}
        result=dict(masks=masks,arrays=arrays,center=z['center'].copy(),psf=float(z['psf_fwhm']),full=z['full'].astype(bool),domain=z['domain'].astype(bool))
    union=np.zeros((300,300),bool)
    for mask in masks.values():
        if np.any(union&mask):raise ValueError('Overlapping atom masks')
        union|=mask
    if not np.array_equal(union,result['full']):raise ValueError('Atom union differs from full support')
    return result



