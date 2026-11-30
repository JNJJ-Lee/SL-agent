const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
class Element{constructor(){this.children=[];}append(...nodes){this.children.push(...nodes);}replaceChildren(...nodes){this.children=nodes;}}
const elements=new Map(),get=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);};
const document={getElementById:get,createElement:()=>new Element(),createTextNode:text=>({textContent:text})},window={};
const html=fs.readFileSync('experiments/hybrid_line_b/dashboard_ui/manual.html','utf8');
const source=html.match(/<script>([\s\S]*?)<\/script>/)[1].replace('refresh();setInterval(refresh,2000);','window.paint=paint;');
vm.runInNewContext(source,{document,window});
window.paint({status:'incomplete',files:[],current:'系统组合：模型服务连接失败',runs:[{file:'chosen.fits',status:'incomplete',grade:'insufficient',error:'connection_error'}],history:[{job:'u1',status:'incomplete',attempted:1,total:18,estimated_RMB:.5,current:'connection_error'}]});
assert.ok(get('notice').textContent.includes('连接失败'));
assert.equal(get('rows').children[0].children[3].textContent,'connection_error');
assert.equal(get('rows').children[0].children[2].textContent,'未评级（证据不足）');
assert.equal(get('history-box').hidden,false);
assert.ok(get('history').children[0].children[0].textContent.includes('1/18'));
assert.equal(get('history').children[0].children[0].href,'/result/u1/流程.html');
assert.equal(get('start').disabled,true);
console.log('Manual UI exposes interruption reasons and saved batches without starting work.');
