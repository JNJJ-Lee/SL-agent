"""Boot both loopback services without model requests, check assets and guards."""
from pathlib import Path
import json,os,re,subprocess,sys,threading,time,urllib.request,urllib.error,queue

root=Path(__file__).resolve().parents[1]
env=os.environ.copy();env.pop('DEEPSEEK_API_KEY',None)
env['PYTHONPATH']=str(root/'src')
proc=subprocess.Popen([sys.executable,'-u','run_b_ui.py','--port','0','--human-port','0','--no-browser'],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
lines=queue.Queue();seen=[];ports={}
def consume():
    for line in proc.stdout:lines.put(line)
threading.Thread(target=consume,daemon=True).start()
def get(base,path):return urllib.request.urlopen(base+path,timeout=10).read()
try:
    deadline=time.monotonic()+90
    while len(ports)<2 and time.monotonic()<deadline:
        try:line=lines.get(timeout=1)
        except queue.Empty:
            if proc.poll() is not None:break
            continue
        seen.append(line)
        for key,prefix in [('human','B human correction:'),('import','B line local control:')]:
            if prefix in line:ports[key]=re.search(r'http://127\.0\.0\.1:\d+',line).group()
    assert len(ports)==2,''.join(seen)
    assert ports['human']!=ports['import']
    assert b'<html' in get(ports['human'],'/').lower()
    health=urllib.request.Request(ports['human']+'/health',headers={'Origin':'null'})
    with urllib.request.urlopen(health,timeout=10) as response:
        assert response.headers.get('Access-Control-Allow-Origin')=='*'
        assert json.loads(response.read())=={'service':'lensagent-human','ready':True}
    with urllib.request.urlopen(ports['human']+'/',timeout=10) as response:
        assert response.headers.get('Access-Control-Allow-Origin') is None
    assert get(ports['human'],'/ui/human.js')
    assert get(ports['human'],'/ui/human.css')
    assert isinstance(json.loads(get(ports['human'],'/runs')),list)
    assert b'<html' in get(ports['import'],'/').lower()
    assert isinstance(json.loads(get(ports['import'],'/status')),dict)
    overview=get(ports['import'],'/overview').decode('utf8')
    for removed in ('id="reference-button"','人工局部参考对照','拼接与组合接口试验','第二种前景拟合','程序评级离线实验'):
        assert removed not in overview,removed
    assert 'id="human-edit"' in overview and '编辑服务未启动' in overview
    assert ports['human'] in overview
    assert ports['import'] in overview and 'file:///' not in overview
    assert b'__IMPORT_PORT__' not in get(ports['human'],'/ui/human.js')
    from PIL import Image
    asset=root/'outputs/hybrid_line_b/dashboard/assets'/('0'*64+'.png')
    asset.parent.mkdir(parents=True,exist_ok=True);Image.new('RGB',(2,2)).save(asset)
    try:assert get(ports['import'],'/outputs/hybrid_line_b/dashboard/assets/'+asset.name)==asset.read_bytes()
    finally:asset.unlink()
    req=urllib.request.Request(ports['human']+'/draft',data=b'{}',headers={'Content-Type':'application/json'})
    try:urllib.request.urlopen(req,timeout=10)
    except urllib.error.HTTPError as exc:assert exc.code==403
    else:raise AssertionError('Missing edit token accepted')
    assert not list((root/'.lensagent_llm').rglob('budget*.json'))
    print('BOTH UI SERVICES PASSED: assets, overview, source verification, request guard; zero API calls')
finally:
    proc.terminate()
    try:proc.wait(timeout=15)
    except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
