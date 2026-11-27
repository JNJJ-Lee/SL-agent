// Exercise scoped handoff presentation without a browser, server, or API.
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
const run={id:'scoped::C104_r1',case:'C104',name:'C104_r1',recommended:true,stages:[]};
get('dashboard-data').textContent=JSON.stringify({data:{runs:[run],images:{}},release:{}});
const window={addEventListener(){}},location={hash:'#backend'};
const source=fs.readFileSync('experiments/hybrid_line_b/dashboard_ui/app.js','utf8').replace(/\r\n/g,'\n');
vm.runInNewContext(source.replace(/  render\(\);\n\}\)\(\);\n$/,'  window.panelForTest=nodePanel; window.uiForTest=ui;\n})();\n'),{document,window,location});
const text=node=>[node.textContent||'',...node.children.map(text)].join(' ');
function render(selection){const s={id:'stitch',title:'碎片拼接',kind:'agent',status:'completed',summary:'',rounds:[],process:[],images:[],claims:[],uncertainties:[],selection_summary:{phase_directories:[],...selection}};window.uiForTest.run.stages=[s];return text(window.panelForTest(s));}
const retained=render({status:'selected',selected:[{id:'I1',label:'[S1]'},{id:'I2',label:'[S2 + S3]'}],validation_warnings:['global reason mismatch'],
  merge_proposals:[{id:'I2',label:'[S2 + S3]'}],standalone_preserved:[{id:'I1',label:'[S1]'}],separate_alternatives:[],
  image_dispositions:[{image_id:'I1',disposition:'single_independent',reason:'retained separately'},{image_id:'I2',disposition:'assembled_complete',reason:'assembled'}],
  support_facts:[{image_id:'I1',structures:['S1'],support_kind:'single_structure'},{image_id:'I2',structures:['S2','S3'],support_kind:'multi_structure'}]});
assert.ok(retained.includes('保留 1 个拼接候选')&&retained.includes('保持单结构：[S1]'));
assert.ok(!retained.includes('方案1：[S1]'));
assert.ok(retained.includes('已接受选择仍有效')&&retained.includes('global reason mismatch'));
assert.ok(retained.includes('模型逐像声明')&&retained.includes('单独保留的独立像')&&retained.includes('已拼接完整的像'));
assert.ok(retained.includes('程序结构支持事实')&&retained.includes('单结构支持')&&retained.includes('多结构支持'));
const draft=render({status:'not_submitted',selected:[],decision_drafts:[{valid_ids:['I1'],invalid_ids:['BAD'],submitted_arguments:{reason:'draft reason'}}]});
assert.ok(draft.includes('收尾草稿')&&draft.includes('不是最终选择')&&draft.includes('BAD')&&draft.includes('I1'));
assert.ok(!draft.includes('明确保留 1 个方案'));
console.log('Scoped labels, structural support, non-discarding warnings, and separate draft contracts passed.');
