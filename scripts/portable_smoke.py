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
else:
    assert list((work/"result").rglob("observation.json"))
print("NEW INPUT SMOKE PASSED; no previous inventory, no API calls")
