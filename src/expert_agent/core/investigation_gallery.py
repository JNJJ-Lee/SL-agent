"""Self-contained human view of the actual investigation artifacts.

Rendered science images are for the human only and never enter model payloads.
"""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image

from .integrated_investigation import describe_science


def _png(plane,rms):
    scaled=np.arcsinh(plane/np.maximum(rms,1e-30)/3.)
    low,high=np.percentile(scaled,[1,99.5])
    if high<=low:high=low+1.
    display=np.flipud(np.uint8(np.clip((scaled-low)/(high-low),0,1)*255))
    buffer=io.BytesIO();Image.fromarray(display).save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')


def build_gallery(folder,items):
    cases=[]
    for order,result,broker,private in items:
        x,y=private['offset'];h,w=private['shape'];center=private['center'];cut=(slice(y,y+h),slice(x,x+w))
        packet=result['packet'];positions={mid:dict(x=m['relative_xy'][0]+center[0]-x+.5,
            y=h-(m['relative_xy'][1]+center[1]-y+.5),unit_id=m['unit_id']) for mid,m in packet['measurements'].items()}
        cases.append(dict(order=order,scene_id=result['scene_id'],status=result['status'],origin=result['execution_origin'],
            width=w,height=h,positions=positions,first_relative_xy=packet['measurements'][next(iter(positions))]['relative_xy'],
            raw_png=_png(broker.arrays[0][cut],broker.arrays[1][cut]),
            residual_png=_png(broker.arrays[3][cut],broker.arrays[1][cut]),
            scenarios=result['registered_scenarios'],checks=describe_science(packet),claims=result['claims'],
            replies=result['replies'],final=result['final_assessment'],events=result['events'],
            actual_model_calls=result['actual_model_calls'],client_calls=result['client_calls']))
    payload=json.dumps(cases,ensure_ascii=False,allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    text=HTML.replace('__CASE_PAYLOAD__',payload)
    Path(folder).mkdir(parents=True,exist_ok=True);(Path(folder)/'index.html').write_text(text,encoding='utf8')
    return text


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LensAgent 自动调查结果</title><style>
:root{color-scheme:light dark;--bg:#f6f7f8;--fg:#1f252c;--panel:#fff;--line:#d5dce2;--muted:#53616e;--mark:#ffad36;--other:#aebac4;--query:#e57cd3}
@media(prefers-color-scheme:dark){:root{--bg:#171b20;--fg:#e8edf1;--panel:#222831;--line:#414c57;--muted:#c1cbd4}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1140px;margin:auto;padding:24px}h1{font-size:24px;margin:0 0 8px}h2{font-size:19px;margin:24px 0 10px}
p{margin:8px 0}select,button{font:inherit;padding:5px 9px;background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:5px}
label{display:inline-flex;align-items:center;gap:8px;flex-wrap:wrap}.controls{display:flex;gap:18px;flex-wrap:wrap;margin:14px 0}
.notice{border-left:4px solid var(--mark);padding:10px 14px;background:var(--panel)}.muted{color:var(--muted)}
.images{display:grid;grid-template-columns:1fr 1fr;gap:16px}.image{background:#090a0c;color:#fff}.image p{padding:6px 10px;margin:0}.image svg{display:block;width:100%;height:auto}
.point{fill:var(--other);fill-opacity:.35;stroke:#13171a;stroke-width:.25}.point.selected{fill:var(--mark);fill-opacity:.95;stroke:#090909;stroke-width:.35}
.query-path{fill:none;stroke:var(--query);stroke-width:.65;stroke-dasharray:1.8 1.2}.query-point{fill:none;stroke:var(--query);stroke-width:.7}
svg text{fill:#ffe2ad;paint-order:stroke;stroke:#151515;stroke-width:.5;font-size:3px;pointer-events:none}
.columns{display:grid;grid-template-columns:1fr 1fr;gap:18px}.section{background:var(--panel);padding:14px 17px;border:1px solid var(--line);border-radius:7px;margin:10px 0}
ul{padding-left:22px;margin:8px 0}table{width:100%;border-collapse:collapse}td,th{padding:8px 5px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
pre{white-space:pre-wrap;word-break:break-word;font-size:13px;max-width:100%}.badge{display:inline-block;padding:2px 7px;border:1px solid var(--line);border-radius:4px;font-size:14px}
@media(max-width:700px){main{padding:15px}.images,.columns{grid-template-columns:1fr}h1{font-size:21px}}
</style><main>
<h1>自动调查：观测 → 组合 → 查证 → 更新</h1>
<div id="mode" class="notice"></div>
<div class="controls"><label>案例 <select id="case"></select></label><label>方案 <select id="scenario"></select></label><label>像分组 <select id="grouping"></select></label><label>源分区 <select id="partition"></select></label><label>着色 <select id="color"><option value="image">待检验的像</option><option value="source">待检验的背景源</option><option value="members">采用的位置</option></select></label><label><input id="marks" type="checkbox" checked>标出测量位置</label></div>
<p class="muted">彩色：当前待检验分组；灰色：仍保留的其他观测。相同颜色只是某套解释的假设，不表示已确认同像或同源。紫色虚线：请求测量的路径，不表示已经发现了一条弧。图仅供人查看，LLM只接收匿名数值。</p>
<div id="group-legend" class="section"></div>
<div class="images"><div class="image"><p>原图</p><svg id="raw" role="img" aria-label="原图及真实测量位置"></svg></div><div class="image"><p>固定前景扣除后的残差</p><svg id="residual" role="img" aria-label="残差及真实测量位置"></svg></div></div>
<p class="muted">显示采用各自的asinh拉伸；亮暗显示不参与科学测量，也不能据此直接比较通量。</p>
<h2>这套方案在解释什么</h2><div id="proposal" class="section"></div>
<div class="section muted">固定观测 → 提出可比较的组合 → 按科学规则查证 → 只读补测 → 更新或保留未知。方案和检查分支可以增加；原观测不被覆盖。</div>
<div class="columns"><div><h2>程序实际知道什么</h2><div id="facts" class="section"></div></div><div><h2>同像、同源与其他解释</h2><div id="relation" class="section"></div></div></div>
<h2>方案之间怎样比较</h2><div id="comparisons"></div>
<h2>科学规则怎样用到当前方案</h2><div id="rules"></div>
<h2>实际查证及解释变化</h2><div id="queries"></div>
<h2>本次怎样结束</h2><div id="conclusion" class="section"></div>
<details class="section"><summary>展开科学限制、原始节点及失败原因</summary><pre id="details"></pre></details>
</main><script id="case-data" type="application/json">__CASE_PAYLOAD__</script><script>
const rows=JSON.parse(document.getElementById('case-data').textContent);let ci=0,si=0;
const $=id=>document.getElementById(id);const esc=x=>String(x??'不可得').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number=x=>x===null||x===undefined?'不可得':typeof x==='number'?Number(x.toPrecision(6)).toString():String(x);
function options(el,values){el.replaceChildren();values.forEach((v,i)=>{const o=document.createElement('option');o.value=i;o.textContent=v;el.append(o)});el.value='0'}
const palette=['#ffb347','#74d9ff','#e89cfa','#8ce6a0','#ff8b91','#dedc7a','#b4adff','#f5c7a9'];
function groupMap(s){const g=s?.image_groupings[Number($('grouping').value)||0],parts=s?.source_partitions.filter(p=>p.image_grouping_id===g?.id)||[],part=parts[Number($('partition').value)||0];let groups=[];
if($('color').value==='image')groups=g?.groups||[];else if($('color').value==='source')groups=(part?.groups||[]).map(p=>({id:p.id,members:p.image_ids.flatMap(i=>g.groups.find(v=>v.id===i)?.members||[])}));else groups=s?[{id:'当前采用位置',members:s.members}]:[];
const colors={},labels={};groups.forEach((v,i)=>v.members.forEach(mid=>{colors[mid]=palette[i%palette.length];labels[mid]=v.id}));return {colors,labels,groups,g,part}}
function point(c,xy){return {x:xy[0]+c.positions[Object.keys(c.positions)[0]].x-c._firstXY[0],y:c.positions[Object.keys(c.positions)[0]].y-(xy[1]-c._firstXY[1])}}
function draw(id,c,s){const svg=$(id),selected=new Set(s?.members||[]),mapping=groupMap(s),ns='http://www.w3.org/2000/svg';svg.replaceChildren();svg.setAttribute('viewBox',`0 0 ${c.width} ${c.height}`);
const image=document.createElementNS(ns,'image');image.setAttribute('href',id==='raw'?c.raw_png:c.residual_png);image.setAttribute('width',c.width);image.setAttribute('height',c.height);svg.append(image);
if(!$('marks').checked)return;for(const [mid,p]of Object.entries(c.positions)){const circle=document.createElementNS(ns,'circle');circle.setAttribute('cx',p.x);circle.setAttribute('cy',p.y);circle.setAttribute('r',selected.has(mid)?1.0:.65);circle.setAttribute('class','point'+(selected.has(mid)?' selected':''));if(mapping.colors[mid])circle.setAttribute('style','fill:'+mapping.colors[mid]);const t=document.createElementNS(ns,'title');t.textContent=mid+' · '+p.unit_id+' · '+(mapping.labels[mid]||'未采用');circle.append(t);svg.append(circle);if(selected.has(mid)){const tx=document.createElementNS(ns,'text');tx.setAttribute('x',p.x+1.2);tx.setAttribute('y',p.y-1.1);tx.textContent=mid;svg.append(tx)}}
for(const r of Object.values(c.replies)){if(s&&r.request.hypothesis_id!==s.id)continue;const a=r.request.arguments;if(a.vertices){const line=document.createElementNS(ns,'polyline');line.setAttribute('points',a.vertices.map(v=>{const p=point(c,[v.x,v.y]);return `${p.x},${p.y}`}).join(' '));line.setAttribute('class','query-path');svg.append(line)}else if(a.relative_xy){const p=point(c,a.relative_xy),circle=document.createElementNS(ns,'circle');circle.setAttribute('cx',p.x);circle.setAttribute('cy',p.y);circle.setAttribute('r',1.8);circle.setAttribute('class','query-point');svg.append(circle)}}}
function render(){const c=rows[ci],s=c.scenarios[si],d=s?c.checks[s.id]:null;
const map=groupMap(s);$('group-legend').innerHTML=map.groups.map((v,i)=>`<span style="color:${palette[i%palette.length]};background:#20242a;padding:3px 7px;display:inline-block;margin:3px">${esc(v.id)}：${esc(v.members.join('、'))}</span>`).join('')||'没有已登记的可显示分组。';
$('mode').textContent=(c.origin==='live_model'?'真实模型调查':c.origin==='saved_model_query_audit'?'真实模型问题的离线查证：未完成模型回访':'程序测试流程：不是新的模型科学判断')+' ｜ 状态：'+c.status+' ｜ 本阶段不输出新ABC';
draw('raw',c,s);draw('residual',c,s);
$('proposal').innerHTML=s?`<b>${esc(s.id)}</b><p>${esc(s.reason)}</p><p class="muted">选择的位置：${esc(s.members.join('、'))}。未选位置仍保留。</p>`:'没有提出值得检验的组合；这不等于非透镜。';
$('facts').innerHTML=d?`<ul><li>采用${d.members.length}处测量，其中${d.residual_positive}处局部残差对比为正。</li><li>${d.raw_residual_sign_changes}处原图与残差的对比符号不同。</li><li>${d.both_local_widths_available}处两方向局部剖面宽度均可得，不能当整条弧的形状证明。</li><li>采样半径：${number(d.geometry.minimum_sample_radius_px)}—${number(d.geometry.maximum_sample_radius_px)}原像素。</li><li>采样包围角：${number(d.geometry.sample_enclosing_span_deg)}°；不代表连续弧覆盖。</li></ul>`:'保留全部观测，暂无系统方案。';
const review=c.final?.reviews?.find(r=>r.hypothesis_id===s?.id);let grouping='';if(s){grouping=s.image_groupings.map(g=>`<p>待检验像分组 ${esc(g.id)}：${g.groups.map(v=>esc(v.id)+'〔'+esc(v.members.join('、'))+'〕').join('；')}</p>`).join('');grouping+=s.source_partitions.map(g=>`<p>背景源假设 ${esc(g.id)}，采用${esc(g.image_grouping_id)}：${g.groups.map(v=>esc(v.id)+'〔'+esc(v.image_ids.join('、'))+'〕').join('；')}</p>`).join('')}
$('relation').innerHTML=`${grouping}<p>${esc(review?.relationship_interpretation||'当前同像、同源和共同系统身份仍未确认。')}</p><p class="muted">可靠源颜色尚未建立；不能凭局部混合颜色排除同源，也不能直接确认偶然投影。</p>`;
if(review){$('relation').innerHTML+=`<p>竞争解释（仍未排除）：${esc(review.competitor.reason)}</p><ul>${review.limitations.map(v=>'<li>'+esc(v)+'</li>').join('')}</ul>`}
$('rules').innerHTML=c.claims.filter(v=>v.hypothesis_id===s?.id).map(v=>`<div class="section"><b>${esc(v.id)} · ${esc(({description:'实际描述',qualitative_support:'定性支持',qualitative_concern:'定性疑点',unknown:'仍然未知',not_applicable:'当前不适用'})[v.assessment])}</b><p>${esc(v.reason)}</p><p class="muted">仅作用于${esc(v.scope_members.join('、'))}；所查量：${esc(v.quantity)}。引用：${esc(v.fact_ids.join('、'))}</p></div>`).join('')||'<p>当前没有通过作用范围核验的规则判断。</p>';
$('comparisons').innerHTML=(c.final?.comparisons||[]).map(p=>`<div class="section"><b>${esc(p.left)} 与 ${esc(p.right)}：${esc(p.preference==='undecided'?'暂不能区分':'定性更倾向 '+(p.preference==='left'?p.left:p.right))}</b><p>${esc(p.reason)}</p></div>`).join('')||'<p>当前没有可发布的方案间比较。</p>';
const updates=c.final?.updates||[];$('queries').innerHTML=Object.entries(c.replies).map(([qid,r])=>{const u=updates.find(v=>v.query_id===qid),a=r.answer;let measured='';
if('minimum_residual_contrast'in a)measured=`路径${a.measured_samples}/${a.total_samples}处可测，${a.positive_samples}处正、${a.nonpositive_samples}处非正；局部残差对比范围${number(a.minimum_residual_contrast)}至${number(a.maximum_residual_contrast)}（与原数组同单位）。`;
else if('residual_contrast'in a)measured=`原图局部对比${number(a.raw_contrast)}；残差局部对比${number(a.residual_contrast)}（与原数组同单位）；名义信噪比${number(a.nominal_residual_snr)}。`;
else if('residual_observed_width_px'in a)measured=`原图观测宽度${number(a.raw_observed_width_px)}；残差观测宽度${number(a.residual_observed_width_px)}原像素。不能当源本身宽度。`;
return `<div class="section"><b>${esc(qid)} · ${esc(r.request.question)}</b><p>目的：${esc(r.request.discriminates)}</p><p>实际返回：${esc(r.answer.status)}；新增原生局部读数${r.new_native_measurements}，${r.cache_hit?'命中缓存':'未命中本轮缓存'}。</p><p>${esc(measured)}</p><p>${esc(u?.change||'没有获得完整的模型回访；不发布新的科学结论。')}</p><details><summary>查看实际数值和请求位置</summary><pre>${esc(JSON.stringify({request:r.request,answer:r.answer},null,2))}</pre></details></div>`}).join('')||'<p>本次没有执行额外测量；是否有可用问题见结束原因。</p>';
$('conclusion').innerHTML=`<p>${esc(c.final?.summary||'本次未完整结束，保留原观测、回复和失败记录。')}</p><p>停止原因：${esc(c.final?.stop_reason||c.status)}</p><p class="muted">工程引用检查不证明自由文字推理正确；本页不认证透镜身份或评级收益。</p>`;
$('details').textContent=JSON.stringify({claims:c.claims,reviews:c.final?.reviews,events:c.events.map(e=>({kind:e.kind,stage:e.stage,detail:e.detail}))},null,2)}
options($('case'),rows.map(c=>String(c.order).padStart(3,'0')+'例'));
function selectGrouping(){const s=rows[ci].scenarios[si],g=s?.image_groupings[Number($('grouping').value)||0];options($('partition'),(s?.source_partitions||[]).filter(p=>p.image_grouping_id===g?.id).map(p=>p.id));render()}
function selectScenario(){si=Number($('scenario').value);const s=rows[ci].scenarios[si];options($('grouping'),(s?.image_groupings||[]).map(g=>g.id));selectGrouping()}
function selectCase(){ci=Number($('case').value);si=0;const c=rows[ci];options($('scenario'),c.scenarios.map(s=>s.id+' · '+s.members.length+'个测量位置'));selectScenario()}
$('case').addEventListener('change',selectCase);$('scenario').addEventListener('change',selectScenario);$('grouping').addEventListener('change',selectGrouping);$('partition').addEventListener('change',render);$('color').addEventListener('change',render);$('marks').addEventListener('change',render);
// Native relative-coordinate origin is saved explicitly, never guessed from a hypothesis.
for(const c of rows)c._firstXY=c.first_relative_xy;$('color').value='image';
if(rows.length)selectCase();
</script></html>'''
