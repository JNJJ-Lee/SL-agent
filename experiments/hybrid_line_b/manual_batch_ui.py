"""Loopback HTML control page. Opening the page never starts paid work."""
import argparse, hashlib, json, secrets, threading, webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from .manual_batch import run_selected

MAX_UPLOAD=128*1024*1024


def validate_upload(name,body):
    if not name or any(c in name for c in '/\\:') or Path(name).suffix.lower() not in ('.fits','.fit','.fts'):
        raise ValueError('请选择 FITS 文件，文件名不能包含路径')
    if not body.startswith(b'SIMPLE  ='):raise ValueError('文件不是原始 FITS')
    return name


class Controller:
    def __init__(self,lane):
        self.lane=Path(lane).resolve();self.token=secrets.token_urlsafe(24)
        self.session=secrets.token_hex(4);self.files={};self.jobs={}
        self.lock=threading.RLock();self.worker=None;self.stop_event=threading.Event()
        self.state=dict(status='idle',current='请选择 FITS 文件',runs=[],estimated_RMB=0)
        for path in (self.lane/'outputs/hybrid_line_b').glob('*/summary.json'):
            try:
                summary=json.loads(path.read_text(encoding='utf8'))
                if isinstance(summary,dict) and summary.get('target')=='manual_fits_batch':
                    self.jobs[path.parent.name]=path.parent
            except (OSError,ValueError):pass

    def status(self):
        with self.lock:
            state={**self.state,'files':[dict(name=v['name'],size=v['size']) for v in self.files.values()]}
            state['result_ready']=self.result_path(state.get('job')) is not None
            state['history']=[]
            for job,path in sorted(self.jobs.items(),reverse=True):
                if not (path/'流程.html').is_file():continue
                summary=json.loads((path/'summary.json').read_text(encoding='utf8'))
                state['history'].append(dict(job=job,status=summary.get('status',''),
                    total=summary.get('total',0),attempted=len(summary.get('runs',[])),
                    current=summary.get('current',''),estimated_RMB=summary.get('estimated_RMB',0)))
            return state

    def busy(self):return self.worker is not None and self.worker.is_alive()

    def upload(self,name,body):
        validate_upload(name,body);digest=hashlib.sha256(body).hexdigest()
        with self.lock:
            if self.busy():raise ValueError('运行中不能更换输入')
            if digest not in self.files:
                directory=self.lane/'outputs/.bu'/self.session;directory.mkdir(parents=True,exist_ok=True)
                path=directory/(digest[:20]+'.fits');path.write_bytes(body)
                self.files[digest]=dict(name=name,path=str(path),size=len(body),sha256=digest)
        return self.status()

    def clear(self):
        with self.lock:
            if self.busy():raise ValueError('运行中不能清空')
            self.files={}
        return self.status()

    def start(self,budget):
        import math
        with self.lock:
            if self.busy():raise ValueError('已有批次正在运行')
            if not math.isfinite(budget) or not 0<budget<=20:raise ValueError('总预算须大于0且不超过20元')
            if not self.files:raise ValueError('请先选择 FITS')
            files=list(self.files.values());job='u'+datetime.now().strftime('%m%d%H%M%S')+secrets.token_hex(2)
            output=self.lane/'outputs/hybrid_line_b'/job;self.jobs[job]=output
            self.stop_event=threading.Event();self.state=dict(status='running',current='开始准备',runs=[],estimated_RMB=0,job=job)
            def progress(value):
                from expert_agent.core.llm_client import atomic_json
                names={Path(v['path']).name:v['name'] for v in files}
                shown={**value,'runs':[{**r,'file':names.get(r['file'],r['file'])} for r in value.get('runs',[])]}
                for key,name in names.items():shown['current']=shown.get('current','').replace(key,name)
                with self.lock:self.state={**shown,'job':job}
                if output.exists():atomic_json(output/'imports.json',files)
            def work():
                try:run_selected(self.lane,[v['path'] for v in files],output,budget,progress,self.stop_event,
                                 names={v['path']:v['name'] for v in files})
                except Exception as exc:
                    with self.lock:self.state.update(status='failed',current=type(exc).__name__+': '+str(exc)[:400])
            self.worker=threading.Thread(target=work,daemon=True);self.worker.start()
        return self.status()

    def result_path(self,job,filename='流程.html'):
        p=self.jobs.get(job)
        if p is None or filename not in ('流程.html','详细流程.html'):return None
        target=p/filename
        return target if target.is_file() else None


def serve(lane,port=8768,open_browser=True,*,ready=None):
    controller=Controller(lane)
    template=Path(__file__).with_name('dashboard_ui')/'manual.html'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,data,status=200,kind='application/json; charset=utf-8'):
            body=json.dumps(data,ensure_ascii=False).encode() if kind.startswith('application/json') else data
            self.send_response(status);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            host=f'127.0.0.1:{self.server.server_port}'
            if self.headers.get('Host')!=host:return self.reply({'error':'invalid host'},403)
            path=urlsplit(self.path).path
            if path=='/':return self.reply(template.read_text(encoding='utf8').replace('RUN_TOKEN',controller.token).encode(),kind='text/html; charset=utf-8')
            if path=='/status':return self.reply(controller.status())
            if path=='/overview':
                p=controller.lane/'B线流程总览.html'
            elif path.startswith('/outputs/hybrid_line_b/dashboard/assets/'):
                # Dashboard PNG names are content hashes; no arbitrary files.
                name=path.removeprefix('/outputs/hybrid_line_b/dashboard/assets/')
                if not __import__('re').fullmatch(r'[0-9a-f]{64}\.png',name):return self.reply({'error':'unknown asset'},404)
                p=controller.lane/'outputs/hybrid_line_b/dashboard/assets'/name
                if not p.is_file():return self.reply({'error':'asset missing'},404)
                return self.reply(p.read_bytes(),kind='image/png')
            elif path.startswith('/result/'):
                parts=unquote(path).split('/')
                p=controller.result_path(parts[2],parts[3]) if len(parts)==4 else None
            else:p=None
            if p is None or not p.is_file():return self.reply({'error':'页面尚未生成'},404)
            return self.reply(p.read_bytes(),kind='text/html; charset=utf-8')
        def do_POST(self):
            host=f'127.0.0.1:{self.server.server_port}';origin=self.headers.get('Origin')
            if self.headers.get('Host')!=host or (origin and origin!='http://'+host) or self.headers.get('X-Run-Token')!=controller.token:
                return self.reply({'error':'无效的本地请求'},403)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<=size<=MAX_UPLOAD:raise ValueError('单个文件不能超过128 MB')
                body=self.rfile.read(size);path=urlsplit(self.path).path
                if path=='/upload':result=controller.upload(unquote(self.headers.get('X-Filename','')),body)
                elif path=='/clear':result=controller.clear()
                elif path=='/start':result=controller.start(float(json.loads(body)['budget']))
                elif path=='/stop':controller.stop_event.set();result=controller.status()
                else:return self.reply({'error':'unknown action'},404)
                self.reply(result)
            except (ValueError,KeyError,TypeError) as exc:self.reply({'error':str(exc)},400)
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    if ready is not None:ready(server.server_port)
    url=f'http://127.0.0.1:{server.server_port}/';print('B line local control: '+url,flush=True)
    if open_browser:webbrowser.open(url)
    try:server.serve_forever()
    finally:server.server_close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8768);p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    serve(Path(__file__).resolve().parents[2],a.port,not a.no_browser)


if __name__=='__main__':main()
