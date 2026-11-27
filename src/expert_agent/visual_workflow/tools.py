"""Small allowlist of native read-only tools, never executes generated code."""
import math
from pathlib import Path
import numpy as np
from ..vision.numeric_scene_measurements import aperture_probe
from ..vision.local_observation_measurements import directional_profile
from ..vision.structure_measurement import _psf_width
from .evidence import load_observations, crop_evidence


def definitions():
    common={k:{'type':'string'} for k in ['purpose','discriminator','change_condition']}
    specs=[('crop_evidence','查看同一图像的局部裁剪，沿用整图拉伸。',dict(image_type={'type':'string'},cx={'type':'integer'},cy={'type':'integer'},half={'type':'integer','minimum':2,'maximum':64})),
           ('aperture_contrast','同位置原图/冻结前景/残差的局部对比；非真实源通量。',dict(x={'type':'number'},y={'type':'number'})),
           ('local_profile','原图与冻结残差的指定方向剖面，非源固有宽度。',dict(x={'type':'number'},y={'type':'number'},angle_deg={'type':'number'}))]
    return [dict(type='function',function=dict(name=name,description=description,parameters=dict(type='object',properties=common|args,required=list(common)+list(args),additionalProperties=False))) for name,description,args in specs]


def execute(name,args,bundle,out):
    spec=next((x['function']['parameters'] for x in definitions() if x['function']['name']==name),None)
    if not spec or not isinstance(args,dict) or set(args)!=set(spec['required']):raise ValueError('Closed tool arguments required')
    for k in ('purpose','discriminator','change_condition'):
        if not isinstance(args[k],str) or not args[k].strip() or len(args[k])>1000:raise ValueError('Explicit tool purpose required')
    if name=='crop_evidence':
        result=crop_evidence(bundle,args['image_type'],args['cx'],args['cy'],args['half'],Path(out))
        return dict(status='completed',image=result,not_independent_evidence=True)
    arrays=load_observations(bundle);raw=arrays['data'];h,w=raw.shape
    for k in ('x','y'):
        v=args[k]
        if type(v) not in (int,float) or not math.isfinite(v):raise ValueError('Finite XY required')
    if not (0<=args['x']<w and 0<=args['y']<h):raise ValueError('Out of image')
    psf=_psf_width(arrays['psf'])
    if psf is None or not math.isfinite(psf) or psf<=0: return dict(status='unavailable',reason='observed_PSF_width_unavailable',not_negative_evidence=True)
    planes=[arrays[k] for k in ['data','rms','model','residual']]
    if name=='aperture_contrast':result=aperture_probe(*planes,[args['x'],args['y']],psf)
    else:
        angle=args['angle_deg']
        if type(angle) not in (int,float) or not math.isfinite(angle) or not -360<=angle<=360:raise ValueError('Bounded finite angle required')
        a=math.radians(angle);result=directional_profile(*planes,[args['x'],args['y']],[math.cos(a),math.sin(a)],psf)
    return dict(status='completed',measurement=result,psf_fwhm_px=psf,psf_source='existing_observation_kernel; not new certification',
                coordinate='native full-image xy',physical_connection='unresolved',same_source='unresolved',not_independent_evidence=True)
