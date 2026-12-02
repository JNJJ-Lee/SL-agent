"""Loopback editor service. Reading/saving never starts a model; Apply starts one new version."""
import argparse,base64,io,json,secrets,threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
import numpy as np
from PIL import Image
from expert_agent.core.llm_client import atomic_json
from .human_guidance import source,validate,read

UI=Path(__file__).with_name('dashboard_ui')


def image_url(plane,arrays):
    from matplotlib import colormaps
    valid=np.isfinite(arrays['rms'])&(arrays['rms']>0);scale=float(np.median(arrays['rms'][valid]))
    if plane=='residual':rgb=colormaps['RdBu_r'](np.clip((arrays['residual']/np.maximum(arrays['rms'],1e-30)+5)/10,0,1))[...,:3]
    else:
        a=arrays['data' if plane=='raw' else 'model'];v=np.arcsinh((a-(np.nanmedian(a) if plane=='raw' else 0))/scale/3)
        lo,hi=np.nanpercentile(v,[2,99.8]);v=np.nan_to_num(np.clip((v-lo)/max(hi-lo,1e-12),0,1));rgb=np.repeat(v[...,None],3,axis=2)
    out=io.BytesIO();Image.fromarray(np.uint8(np.rint(np.flipud(rgb)*255))).save(out,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode()


class Controller:
    def __init__(self,lane):
        self.lane=Path(lane).resolve();self.root=self.lane/'outputs/hybrid_line_b/human_ui';self.root.mkdir(parents=True,exist_ok=True)
        self.token=secrets.token_urlsafe(24);self.lock=threading.RLock();self.jobs={}

    def sample(self,identity):
        p=source(self.lane,identity);s=p['state'];masks=p['masks'];arrays=p['context']['arrays']
        union=np.logical_or.reduce(list(masks.values()));yy,xx=np.where(union)
        bounds=[max(0,int(xx.min())-12),max(0,int(yy.min())-12),min(300,int(xx.max())+13),min(300,int(yy.max())+13)]
        center=p['context']['center'];relations=s['relations']
        selected=s.get('nodes',{}).get('system',{}).get('decision',{}).get('ids',[])
        systems=[[relations['images'][i] for i in relations['systems'][h]] for h in selected]
        stitch=s.get('nodes',{}).get('stitch',{}).get('decision',{}).get('ids',[])
        groups=[relations['images'][i] for i in stitch] or [[k] for k in sorted(masks)]
        return dict(source=p['token'],filename=p['raw'].name,center=np.asarray(center).tolist(),bounds=bounds,
                    foreground_seed=np.flatnonzero(np.isfinite(arrays['model'])&(arrays['model']>max(float(np.nanmax(arrays['model']))*.05,0))).tolist(),
                    masks={k:np.flatnonzero(v).tolist() for k,v in masks.items()},stitch=groups,systems=systems,
                    images={k:image_url(k,arrays) for k in ('raw','model','residual')},parent_version=s['version'],
                    method=p['binding'].get('foreground_method'),human_assisted='human_guidance' in read(p['run']/'input_binding.json'))

    def save(self,payload):
        validate(self.lane,payload);key=secrets.token_hex(12)
        path=self.root/'drafts'/(key+'.json');path.parent.mkdir(exist_ok=True)
        with path.open('x',encoding='utf8') as stream:json.dump(payload,stream,ensure_ascii=False,allow_nan=False)
        return dict(draft=key,status='saved',model_calls=0)

    def draft(self,key):
        if not isinstance(key,str) or len(key)!=24 or any(c not in '0123456789abcdef' for c in key):raise ValueError('invalid draft ID')
        return read(self.root/'drafts'/(key+'.json'))

    def start(self,key):
        payload=self.draft(key);validate(self.lane,payload)
        with self.lock:
            if any(v['status']=='running' for v in self.jobs.values()):raise ValueError('已有人工重算在执行；请等待完成')
            job='human_'+secrets.token_hex(8);output=self.lane/'outputs/hybrid_line_b'/job
            state=dict(status='running',current='准备人工重算',job=job);self.jobs[job]=state
            def progress(value):
                with self.lock:state.update(value)
            def work():
                from .human_rerun import execute
                try:execute(self.lane,payload,output,progress)
                except Exception as exc:
                    progress(dict(status='failed',current=type(exc).__name__+': '+str(exc)[:700]))
                    output.mkdir(exist_ok=True);atomic_json(output/'failure.json',dict(error=str(exc),type=type(exc).__name__))
            threading.Thread(target=work,daemon=True).start()
            return dict(state)


def serve(lane,port=8769,*,ready=None):
    controller=Controller(lane)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,data,status=200,kind='application/json; charset=utf-8',public_health=False):
            body=json.dumps(data,ensure_ascii=False,allow_nan=False).encode() if kind.startswith('application/json') else data
            self.send_response(status)
            if public_health:self.send_header('Access-Control-Allow-Origin','*')
            self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def valid_host(self):return self.headers.get('Host')==f'127.0.0.1:{self.server.server_port}'
        def do_GET(self):
            if not self.valid_host():return self.reply({'error':'invalid host'},403)
            url=urlsplit(self.path);q=parse_qs(url.query)
            try:
                if url.path=='/health':return self.reply(dict(service='lensagent-human',ready=True),public_health=True)
                if url.path=='/':return self.reply((UI/'human.html').read_bytes().replace(b'__RUN_TOKEN__',controller.token.encode()),kind='text/html; charset=utf-8')
                if url.path=='/sample':return self.reply(controller.sample(q.get('id',[''])[0]))
                if url.path=='/draft':return self.reply(controller.draft(q.get('id',[''])[0]))
                if url.path=='/status':
                    job=q.get('job',[''])[0]
                    with controller.lock:state=controller.jobs.get(job)
                    if state is None and __import__('re').fullmatch('human_[0-9a-f]{16}',job):
                        root=controller.lane/'outputs/hybrid_line_b'/job
                        if (root/'completed.json').is_file():state=dict(status=read(root/'completed.json')['status'],current='已保存的人工版本',result=read(root/'completed.json'))
                        elif (root/'failure.json').is_file():state=dict(status='failed',current=read(root/'failure.json')['error'])
                    if state is None:raise ValueError('Unknown job')
                    return self.reply(dict(state))
                if url.path=='/runs':
                    # Only public run identifiers, never arbitrary local paths or credentials.
                    paths=sorted((controller.lane/'outputs/hybrid_line_b').glob('*/runs/*/state.json'),key=lambda p:p.stat().st_mtime,reverse=True)
                    return self.reply([dict(id=p.parents[2].name+'::'+p.parent.name,label=read(p.parent/'run_summary.json').get('file','')+' / '+p.parents[2].name+' / '+p.parent.name) for p in paths if (p.parent/'input_binding.json').is_file() and (p.parent/'run_summary.json').is_file()])
                if url.path=='/result':
                    job=q.get('job',[''])[0]
                    if not __import__('re').fullmatch('human_[0-9a-f]{16}',job):raise ValueError('invalid job')
                    return self.reply((controller.lane/'outputs/hybrid_line_b'/job/'流程.html').read_bytes(),kind='text/html; charset=utf-8')
                if url.path.startswith('/ui/'):
                    name=url.path[4:]
                    if name not in ('human.js','human.css','style.css','glass.css'):raise ValueError('Unknown asset')
                    body=(UI/name).read_bytes()
                    if name=='human.js':body=body.replace(b'__IMPORT_PORT__',str(int(__import__('os').environ.get('LENSAGENT_IMPORT_UI_PORT','8768'))).encode())
                    return self.reply(body,kind='text/javascript; charset=utf-8' if name.endswith('.js') else 'text/css; charset=utf-8')
                return self.reply({'error':'not found'},404)
            except (ValueError,KeyError,OSError) as exc:return self.reply({'error':str(exc)},400)
        def do_POST(self):
            host=f'127.0.0.1:{self.server.server_port}'
            if not self.valid_host() or self.headers.get('Origin') not in (None,'http://'+host) or self.headers.get('X-Human-Token')!=controller.token:return self.reply({'error':'invalid local request'},403)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=16*1024*1024:raise ValueError('Invalid body size')
                data=json.loads(self.rfile.read(size));path=urlsplit(self.path).path
                if path=='/draft':return self.reply(controller.save(data))
                if path=='/apply':return self.reply(controller.start(data['draft']))
                return self.reply({'error':'Unknown action'},404)
            except (ValueError,KeyError,TypeError,OSError) as exc:return self.reply({'error':str(exc)},400)
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    if ready is not None:ready(server.server_port)
    print(f'B human correction: http://127.0.0.1:{server.server_port}/',flush=True)
    try:server.serve_forever()
    finally:server.server_close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8769);args=parser.parse_args()
    serve(Path(__file__).resolve().parents[2],args.port)
