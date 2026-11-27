"""One bounded intervention: add measured old-network support in a selected tile."""
from pathlib import Path
import hashlib
import numpy as np
from scipy import ndimage as ndi
from astropy.io import fits
from PIL import Image, ImageDraw
from expert_agent.core.llm_client import atomic_json
from experiments.llm_first_arc_discovery.core import RawScene


class Regions:
    def __init__(self, scene, arrays, center, threshold, directory):
        self.scene,self.arrays,self.center,self.threshold=scene,arrays,center,threshold
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=False)
        self.current=np.asarray(arrays['structure_pixel_mask'],bool).copy()
        self.version=0;self.delivered={0};self.candidates={};self.history=[]
        self.x0=max(0,min(172,int(round(center[0]))-64))
        self.y0=max(0,min(172,int(round(center[1]))-64))
        self._save('initial old-recognition baseline','not a physical lens identification')

    def bounds(self,tile):
        if not isinstance(tile,str) or len(tile)!=3 or tile[0]!='T' or any(c not in '0123' for c in tile[1:]):
            raise ValueError('Tile must be Txy, x/y in 0..3')
        x=self.x0+int(tile[1])*32;y=self.y0+int(tile[2])*32
        return [x,y,x+32,y+32]

    def measure(self,mask):
        n=int(mask.sum());noise=float(np.sqrt(np.square(self.arrays['rms'][mask]).sum()))
        return dict(pixels=n,raw_sum=float(self.arrays['data'][mask].sum()),
            residual_sum=float(self.arrays['residual'][mask].sum()),
            nominal_residual_snr=float(self.arrays['residual'][mask].sum()/noise) if noise>0 else None,
            connected_components=int(ndi.label(mask,np.ones((3,3)))[1]),
            limitations=['Diagonal RMS only; no foreground-fit uncertainty or covariance.',
                        'Old-network response and positive residual are not lens identity.'])

    def overview(self):
        bounds=[self.x0,self.y0,self.x0+128,self.y0+128]
        result=[]
        for name,scene,mask in [('raw',self.scene,None),('old_mask',self.scene,self.current),
                                ('residual',RawScene(self.arrays['residual'],self.scene.rms,self.scene.header,self.scene.provenance),None)]:
            path=self.directory/(name+'_overview.png')
            view=scene.render(path,bounds=bounds,scale=6,mask=mask)
            result.append(dict(view,kind=name))
        im=Image.open(result[0]['path']).copy();draw=ImageDraw.Draw(im)
        for x in range(4):
            for y in range(4):
                left=x*192;top=(3-y)*192
                draw.rectangle((left,top,left+191,top+191),outline='yellow',width=1)
                draw.text((left+5,top+5),f'T{x}{y}',fill='yellow',stroke_width=1,stroke_fill='black')
        path=self.directory/'tile_guide.png';im.save(path)
        result.append(dict(path=str(path),kind='uniform_coordinate_tiles',bounds=bounds))
        return result

    def inspect(self,tile):
        x0,y0,x1,y1=self.bounds(tile)
        # Fixed halo avoids forcing structure ends onto the coordinate tile border.
        bounds=[max(0,x0-8),max(0,y0-8),min(300,x1+8),min(300,y1+8)]
        a,b,c,d=bounds;roi=np.zeros((300,300),bool);roi[b:d,a:c]=True
        probability=self.arrays['structure_pixel_probability']
        domain=self.arrays['structure_pixel_domain'].astype(bool)&self.scene.valid
        proposals={}
        for factor in (.75,.5):
            labels,n=ndi.label(roi&domain&(probability>=self.threshold*factor),np.ones((3,3)))
            for label in range(1,n+1):
                addition=(labels==label)&~self.current
                if not addition.any():continue
                content=hashlib.sha256(addition.tobytes()).hexdigest()
                if content in proposals:continue
                cid='R'+content[:12];m=self.measure(addition)
                proposals[content]=dict(id=cid,tile=tile,factor=factor,threshold=self.threshold*factor,
                    measurements=m,proposal_only=True,mask=addition)
        selected=sorted(proposals.values(),key=lambda x:-(x['measurements']['nominal_residual_snr'] or 0))[:6]
        results=[]
        for proposal in selected:
            self.candidates[proposal['id']]=proposal
            v=self.scene.render(self.directory/(proposal['id']+'.png'),bounds=bounds,scale=8,mask=proposal['mask'])
            results.append({k:v for k,v in proposal.items() if k!='mask'}|{'view':v})
        raw=self.scene.render(self.directory/(tile+'_raw.png'),bounds=bounds,scale=8)
        result=dict(tile=tile,bounds=bounds,candidates=results,raw_view=raw,
            method='Old response level-set components at 0.75/0.5 of original threshold; fixed engineering options, not calibrated lens cuts.',
            selection_limit='At most six residual-SNR-ranked proposals; this ordering is not physical confidence.')
        atomic_json(self.directory/(tile+'_inspection.json'),result)
        return result

    def _save(self,reason,uncertainty):
        ver=f'V{self.version:04d}';path=self.directory/(ver+'.npy')
        if path.exists():raise ValueError('Version already exists')
        np.save(path,self.current)
        header=self.scene.header.copy();header['BUNIT']='mask'
        fits.PrimaryHDU(self.current.astype(np.uint8),header=header).writeto(self.directory/(ver+'.fits'))
        view=self.scene.render(self.directory/(ver+'.png'),mask=self.current)
        row=dict(version=ver,parent_version=f'V{self.version-1:04d}' if self.version else None,
            reason=reason,uncertainty=uncertainty,measurements=self.measure(self.current),view=view,
            dependent_measurements_invalidated=self.version>0,
            downstream_policy='New scene version required; no old image/system score reused',physical_identity_confirmed=False)
        self.history.append(row);atomic_json(self.directory/'versions.json',self.history)
        return row

    def apply(self,candidate_id,reason,uncertainty):
        if candidate_id not in self.candidates:raise ValueError('Unknown or uninspected candidate')
        if self.version>=2:raise ValueError('At most two changes')
        if not reason.strip() or not uncertainty.strip():raise ValueError('Reason and uncertainty required')
        addition=self.candidates[candidate_id]['mask']&~self.current
        if not addition.any():raise ValueError('No new pixels')
        self.current|=addition;self.version+=1
        return self._save(reason,uncertainty)

    def mark_delivered(self,version):
        self.delivered.add(int(version[1:]))

    def can_finish(self):return self.version in self.delivered
