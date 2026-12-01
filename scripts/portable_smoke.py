from pathlib import Path
import subprocess,sys,tempfile,json
import numpy as np
from astropy.io import fits
root=Path(__file__).resolve().parents[1]
(root/"outputs").mkdir(exist_ok=True)
work=Path(tempfile.mkdtemp(prefix="lens-portable-",dir=root/"outputs"))
y,x=np.indices((300,300));r=np.hypot(x-150,y-150)
data=30*np.exp(-r*r/128)+8*np.exp(-.5*((r-20)/1.3)**2)*(y>150)+np.random.default_rng(812).normal(0,.2,r.shape)
p=work/"fresh.fits"
fits.HDUList([fits.PrimaryHDU(),fits.ImageHDU(data,name="VIS_FLUX"),fits.ImageHDU(np.full(data.shape,.2),name="VIS_RMS")]).writeto(p)
hybrid=(root/"run_b.py").exists()
cmd=[sys.executable,str(root/("run_b.py" if hybrid else "run_traditional.py"))]
cmd+=(["--input",str(p)] if hybrid else ["analyze",str(p)])+["--output",str(work/"result")]
subprocess.run(cmd,cwd=root,check=True,timeout=600)
if hybrid:
    result=json.loads((work/"result/result.json").read_text(encoding='utf8'))
    assert result["status"] in ("prepared","no_structure") and not result["model_called"]
    if result["status"]=="prepared":
        sys.path[:0]=[str(root/"src"),str(root)]
        from expert_agent.autonomous_visual.algorithms import AtomEngine
        b=json.loads((work/"result/evidence/bundle.json").read_text(encoding='utf8'))
        engine=AtomEngine(root,b,work/"proposal-check")
        assert engine.masks
        # Explicit synthetic HUMAN grouping exercises the fresh grading adapter
        # after real own-FITS preparation, without pretending to test LLM choices.
        from expert_agent.autonomous_visual.evidence import load_context
        from expert_agent.core.llm_client import atomic_json
        from expert_agent.autonomous_visual.algorithms import file_sha
        from experiments.hybrid_line_b.pipeline.state import Workspace
        from experiments.hybrid_line_b.science_tools import ScienceTools
        from experiments.hybrid_line_b.live_closure import finalize
        ctx=load_context(b);run=work/'manual-grade/runs/C001_r1'
        with fits.open(p,memmap=False) as hd:header=hd['VIS_FLUX'].header.copy()
        original={'S'+str(i):ctx['masks'][k] for i,k in enumerate(sorted(ctx['masks']),1)}
        state=Workspace(run,ctx['arrays'],original,ctx['center'],header)
        arc=(r>18)&(r<22)&(y>150)
        state.masks={'S1':arc&(x<=150),'S2':arc&(x>150)};state.active=set(state.masks);state._advance('Synthetic explicit human mask/group fixture; not automatic recognition output')
        state.relations={'images':{'I1':['S1','S2']},'systems':{'H1':['I1']}}
        state.nodes={'system':{'version':state.version,'status':'selected','decision':{'ids':['H1'],'outcome':'selected'}}};state.save()
        bp=work/'result/evidence/bundle.json';b['bundle_file']=str(bp.resolve())
        observation=json.loads((work/'result/recognition/observation.json').read_text(encoding='utf8'));method=observation['data_quality']['model_method']
        atomic_json(run/'input_binding.json',{'original':{'bundle_path':str(bp.resolve()),'bundle_sha256':file_sha(bp),'raw_fits_sha256':file_sha(p),'foreground_method':method,'fresh_foreground':True}})
        atomic_json(run/'workflow.json',{'workflow_completed':True,'grade':{'unresolved':{'system':[]}},'human_assisted':True})
        tools=ScienceTools(state,b,root,p,method,True);graded=finalize(tools,{'preferred_systems':['H1']},True)
        assert graded['rules_engine']=='b_final_monotone_20261201',graded
        assert graded['shadow_grade'] in ('A','B','C'),graded
        assert (run/'grading/final_facts.json').is_file()
        print('FRESH FITS + EXPLICIT HUMAN GROUPING + FINAL RATING PASSED; no API; no saved author facts')
else:
    assert list((work/"result").rglob("observation.json"))
print("NEW INPUT SMOKE PASSED; no previous inventory, no API calls")
