// Exercise the actual node panel with a small DOM; no server or model calls.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
class Element{
  constructor(tag){this.tagName=tag;this.children=[];this.style={};this.value='';this.hidden=true;}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;}
  addEventListener(){}
  setAttribute(){}
}
const elements=new Map(),get=id=>{if(!elements.has(id))elements.set(id,new Element('div'));return elements.get(id);};
const document={getElementById:get,createElement:t=>new Element(t),addEventListener(){}};
const stage=selection=>({id:'stitch',title:'碎片拼接',kind:'agent',status:'completed',summary:'旧结束说明',rounds:[],process:[],images:[],claims:[],uncertainties:[],selection_summary:selection});
const base={selected:[],phase_directories:[]};
const run={id:'closure::C104_r1',case:'C104',name:'C104_r1',recommended:true,stages:[]};
get('dashboard-data').textContent=JSON.stringify({data:{runs:[run],images:{}},release:{}});
const window={addEventListener(){}},location={hash:'#backend'};
const source=fs.readFileSync('experiments/hybrid_line_b/dashboard_ui/app.js','utf8').replace(/\r\n/g,'\n');
assert.ok(source.endsWith('  render();\n})();\n'));
vm.runInNewContext(source.replace(/  render\(\);\n\}\)\(\);\n$/,'  window.panelForTest=nodePanel; window.uiForTest=ui;\n})();\n'),{document,window,location});
const text=node=>[node.textContent||'',...node.children.map(text)].join(' ');
function render(selection,extra={}){const s=Object.assign(stage({...base,...selection}),extra);window.uiForTest.run.stages=[s];return text(window.panelForTest(s));}
const interrupted=render({status:'incomplete',outcome:'incomplete',actor:'program',source:'node_decision',reason:'limit',reason_codes:['budget_exhausted']});
assert.ok(interrupted.includes('程序中断')&&interrupted.includes('不是模型主动弃选'));
assert.ok(interrupted.includes('调用或费用预算已用尽')&&!interrupted.includes('明确提交了空选择'));
const deferred=render({status:'abstained',outcome:'deferred',source:'node_decision',reason_codes:['evidence_insufficient']});
assert.ok(deferred.includes('模型明确暂缓选择')&&deferred.includes('证据不足'));
const legacy=render({status:'not_submitted'});
assert.ok(legacy.includes('仅作上下文，未记录未选择的原因')&&legacy.includes('旧结束说明'));
assert.ok(!legacy.includes('程序中断')&&!legacy.includes('模型明确暂缓选择'));
const reused=render({status:'selected',outcome:'reused',source:'node_decision',selected:[{id:'I1',label:'[S1 + S2]'}]});
assert.ok(reused.includes('明确沿用已有选择')&&reused.includes('[S1 + S2]'));
const handoff=render({status:'selected',selected:[]},{id:'system',upstream_selection_summary:{status:'abstained',outcome:'deferred'}});
assert.ok(handoff.includes('主动暂缓选择')&&handoff.includes('未被上游选中的假设仍是候选'));
const css=fs.readFileSync('experiments/hybrid_line_b/dashboard_ui/glass.css','utf8')+fs.readFileSync('experiments/hybrid_line_b/dashboard_ui/style.css','utf8');
assert.match(css,/\.selection-story\s+\.image-card\s*\{[^}]*width:\s*40%/);
console.log('Selection panel outcomes, interruption, legacy context and handoff contracts passed.');
