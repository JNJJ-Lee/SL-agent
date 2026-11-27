"""Known-geometry controls and real native-pixel smoke checks; never reads manual references."""
from pathlib import Path
import json
import numpy as np
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.evidence import load_context
from experiments.hybrid_line_b.pipeline.state import Workspace
from .geometry import analyse,peak_candidates
from .render import diagnostic
from .prepare import prepare


def controls(root):
    results=[];yy,xx=np.indices((300,300));cx,cy=149,149;r=np.hypot(xx-cx,yy-cy);a=np.arctan2(yy-cy,xx-cx)
    arc=(abs(r-25)<1.8)&(a>.15)&(a<2.7)
    for name,point,amplitude in [('off_arc_peak',[165,177],25),('on_arc_knot',[161,171],25),('clean_arc',[161,171],0),('blended_peak',[163,173],25)]:
        peak=(xx-point[0])**2+(yy-point[1])**2<2.8**2
        mask=arc|peak if amplitude else arc.copy()
        signal=arc.astype(float)*4+amplitude*np.exp(-((xx-point[0])**2+(yy-point[1])**2)/2)
        arrays=dict(data=signal,rms=np.ones(signal.shape),residual=signal,model=np.zeros(signal.shape))
        out=root/'controls'/name
        if (out/'state.json').exists():raise ValueError('Offline control already exists')
        state=Workspace(out,arrays,{'S1':mask},[cx,cy],fits.Header())
        result=analyse(mask,point,arrays,2.4);metrics=[]
        contamination=mask&~arc if name in ('off_arc_peak','blended_peak') else np.zeros(mask.shape,bool)
        for c in result['proposals']:
            removed=c['separated'];metrics.append(dict(method=c['method'],arc_pixels_lost=int((removed&arc).sum()),
                arc_fraction_lost=float((removed&arc).sum()/arc.sum()),
                contamination_removed=int((removed&contamination).sum()),contamination_pixels=int(contamination.sum()),
                interpretation='Known synthetic support only; no claim that all excess light is recoverable'))
        view=diagnostic(state,'S1',result,out/'diagnostic.png')
        results.append(dict(control=name,geometry=result['geometry'],proposals=metrics,view=view,mask_truth='known synthetic geometry; hint supplied to tool, no LLM discovery'))
    atomic_json(root/'synthetic_controls.json',results);return results


def main():
    lane=Path(__file__).resolve().parents[3];manifest=prepare(lane);root=lane/'outputs/hybrid_line_b/arc_deblend_20261126'
    values=controls(root)
    checks=[]
    for row in manifest['cases']:
        bundle=json.loads(Path(row['bundle_path']).read_text(encoding='utf8'));ctx=load_context(bundle)
        sid=sorted(ctx['masks'])[0];mask=ctx['masks'][sid];peaks=peak_candidates(mask,ctx['arrays'],ctx['psf'])
        if peaks:
            result=analyse(mask,peaks[0]['point'],ctx['arrays'],ctx['psf'])
            checks.append(dict(case=row['case'],geometry_status=result['geometry']['status'],
                               proposals=len(result['proposals']),point=peaks[0]['point']))
        else:checks.append(dict(case=row['case'],status='no_positive_local_peak'))
    atomic_json(root/'offline_checks.json',dict(real_smoke=checks,API=0,source='automatic peak as engineering smoke, not an oracle or truth'))
    print(json.dumps({'controls':values,'real_smoke':checks},ensure_ascii=False))


if __name__=='__main__':main()
