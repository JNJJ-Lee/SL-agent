// Pure DOM contract test: no browser, server or network.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
class Element{
  constructor(tag){this.tagName=tag;this.children=[];this.style={};this.events={};this.clientWidth=1100;this.clientHeight=560;this.classList={add(){},toggle(){}};}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;}
  setAttribute(k,v){this[k]=v;}
  addEventListener(k,fn){this.events[k]=fn;}
  getBoundingClientRect(){return {left:0,top:0};}
  setPointerCapture(){}
}
const document={createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t)};
const window={};vm.runInNewContext(fs.readFileSync('experiments/hybrid_line_b/dashboard_ui/canvas.js','utf8'),{document,window,requestAnimationFrame:fn=>fn(),Map,Set,Math});
const stage=id=>({id,title:id,kind:'agent',status:'completed',rounds:[{actions:[{}]}],process:[{id:id+':1',operation:'inspect',round:1,status:'rejected'}]});
const run={id:'one',stages:['input','foreground','visual','stitch','system','review','grade'].map(stage),revisits:[]};
const host=new Element('main'),opened=[];
window.LensCanvas(host,run,{},(...args)=>opened.push(args),{inspect:'查看局部图'});
const [toolbar,viewport]=host.children,world=viewport.children[0];
let preventedSelection=false,preventedDrag=false;
viewport.events.selectstart({preventDefault(){preventedSelection=true;}});
viewport.events.dragstart({preventDefault(){preventedDrag=true;}});
assert.ok(preventedSelection&&preventedDrag,'canvas prevents native selection and drag ghosts');
const initial=world.style.transform.match(/translate\(([-\d.]+)px,([-\d.]+)px\) scale\(([-\d.]+)\)/).slice(1).map(Number);
assert.ok(Math.abs(initial[0]+1622*initial[2]/2-viewport.clientWidth/2)<2,'main flow horizontally centered');
assert.ok(Math.abs(initial[1]+108*initial[2]/2-viewport.clientHeight/2)<2,'main flow vertically centered');
assert.equal(world.children.filter(e=>e.className==='canvas-node').length,7);
const card=world.children[1];card.children[0].onclick();assert.equal(opened[0][0],'input');
assert.equal(opened[0][1],'rounds','main node click opens investigation alongside its tree');
let group=world.children.find(e=>e.className==='canvas-group');assert.ok(group);let branch=world.children.find(e=>e.className?.includes('canvas-branch'));
assert.ok(branch,'one investigation click opens complete operation tree');assert.equal(opened.at(-1)[1],'rounds');branch.onclick();assert.equal(opened.at(-1)[1],'process');assert.equal(opened.at(-1)[2],'input:1');
const before=world.style.transform;viewport.events.wheel({preventDefault(){},deltaY:-100,clientX:300,clientY:200});assert.notEqual(world.style.transform,before);
const moved=world.style.transform;
viewport.events.pointerdown({target:{closest(){return null;}},clientX:0,clientY:0,pointerId:1});
viewport.events.pointermove({clientX:100,clientY:20});viewport.events.pointerup();
const beforeClick=opened.length;world.children[1].children[0].onclick();assert.equal(opened.length,beforeClick,'second click collapses instead of reopening');
assert.ok(!host.getExpanded().includes('input'));
const afterPan=world.style.transform;
window.LensCanvas(host,run,{},(...args)=>opened.push(args),{});assert.equal(host.children[1].children[0].style.transform,afterPan);
const controls=host.children[0].children[1];controls.children[5].onclick();
assert.equal(host.children[1].children[0].children.filter(e=>e.className?.includes('canvas-branch')).length,0);
host.children[1].clientWidth=375;controls.children[3].onclick();
const small=Number(host.children[1].children[0].style.transform.match(/scale\(([-\d.]+)\)/)[1]);
controls.children[0].onclick();
const smaller=Number(host.children[1].children[0].style.transform.match(/scale\(([-\d.]+)\)/)[1]);
assert.ok(smaller<small,'zoom out must also shrink a narrow-screen overview');
console.log('Canvas contracts passed: seven nodes, branch fold, event linking, anchored zoom, view persistence.');

// Independent branches occupy separate columns and can grow upwards.
const finalWorld=host.children[1].children[0];finalWorld.children[1].children[1].onclick();finalWorld.children.find(e=>e.className==='canvas-node'&&e.style.left==='236px').children[1].onclick();
const gs=finalWorld.children.filter(e=>e.className==='canvas-group');assert.equal(gs.length,2);assert.notEqual(gs[0].style.left,gs[1].style.left);assert.ok(gs.some(g=>Number.parseFloat(g.style.top)<0));
host.expandAll();assert.equal(finalWorld.children.filter(e=>e.className?.includes('canvas-branch')).length,7);
host.showInvestigation('visual');assert.equal(opened.at(-1)[0],'visual');
const liveViewport=host.children[1],liveWorld=liveViewport.children[0];liveViewport.clientWidth=1100;
const originalCamera=liveWorld.style.transform;
host.frameBeside({left:650,top:0,right:1100,bottom:560});
const framed=liveWorld.style.transform.match(/translate\(([-\d.]+)px,([-\d.]+)px\) scale\(([-\d.]+)\)/).slice(1).map(Number);
assert.ok(framed[0]>=20&&framed[0]+1622*framed[2]<=630,'whole main path remains left of drawer');
liveViewport.events.pointerdown({target:{closest(){return null;}},clientX:0,clientY:0,pointerId:2});
liveViewport.events.pointermove({clientX:80,clientY:40});liveViewport.events.pointerup();
const manuallyMoved=liveWorld.style.transform;
host.frameBeside({left:600,top:0,right:1100,bottom:560});
assert.equal(liveWorld.style.transform,manuallyMoved,'subsequent detail selection preserves manual camera');
host.restoreCamera();assert.equal(liveWorld.style.transform,originalCamera,'close restores original camera across repeated positioning');
liveViewport.clientWidth=375;
host.frameBeside({left:10,top:74,right:365,bottom:350});
const mobile=liveWorld.style.transform.match(/translate\(([-\d.]+)px,([-\d.]+)px\) scale\(([-\d.]+)\)/).slice(1).map(Number);
assert.ok(mobile[1]>=350,'narrow viewport places path below the overlay');host.restoreCamera();
// Fan trial: four real rounds spread sideways; root positions and records stay intact.
const fanHost=new Element('main'),fanStage=stage('visual');
fanStage.process=Array.from({length:4},(_,i)=>({id:'r'+i,operation:'inspect',round:i+1,status:'returned'}));
window.LensCanvas(fanHost,{id:'fan',stages:[fanStage],revisits:[]},{},()=>{},{});
fanHost.showInvestigation('visual');
const fanNodes=fanHost.children[1].children[0].children;
const fanGroups=fanNodes.filter(e=>e.className==='canvas-group');
assert.equal(fanGroups.length,4);assert.ok(new Set(fanGroups.map(e=>e.style.left)).size>=3,'rounds fan horizontally');
assert.equal(fanNodes.filter(e=>e.className==='canvas-node')[0].style.left,'230px','root centers over expanded fan');
const boxes=fanNodes.filter(e=>['canvas-group','canvas-branch','canvas-branch rejected'].includes(e.className)).map(e=>({x:parseFloat(e.style.left),y:parseFloat(e.style.top),w:206,h:e.className==='canvas-group'?44:65}));
for(let i=0;i<boxes.length;i++)for(let j=i+1;j<boxes.length;j++){const a=boxes[i],b=boxes[j];assert.ok(a.x+a.w<=b.x||b.x+b.w<=a.x||a.y+a.h<=b.y||b.y+b.h<=a.y,'fan boxes do not overlap');}
const spacingHost=new Element('main');
const spacingStages=['a','b','c'].map(id=>({...stage(id),process:fanStage.process}));
window.LensCanvas(spacingHost,{id:'spacing',stages:spacingStages,revisits:[]},{},()=>{},{});
spacingHost.showInvestigation('a');spacingHost.showInvestigation('c');
const spacingWorld=spacingHost.children[1].children[0];
let roots=spacingWorld.children.filter(e=>e.className==='canvas-node');
assert.ok(parseFloat(roots[2].style.left)>472,'expanded modules reserve horizontal room');
const groupTops=spacingWorld.children.filter(e=>e.className==='canvas-group').map(e=>parseFloat(e.style.top));
assert.equal(groupTops[0],groupTops[4],'separate expanded modules use same vertical band');
spacingHost.frameBeside({left:650,top:0,right:1100,bottom:560});
const spacedCamera=spacingWorld.style.transform.match(/translate\(([-\d.]+)px,([-\d.]+)px\) scale\(([-\d.]+)\)/).slice(1).map(Number);
assert.ok(spacedCamera[0]+parseFloat(spacingWorld.style.width)*spacedCamera[2]<=630,'drawer clearance uses expanded layout width');
spacingHost.restoreCamera();
roots[0].children[1].onclick();roots=spacingWorld.children.filter(e=>e.className==='canvas-node');
assert.equal(roots[0].style.left,'0px');assert.equal(roots[2].style.left,'702px','collapse releases only its own horizontal space');
spacingHost.resetView();roots=spacingWorld.children.filter(e=>e.className==='canvas-node');
assert.equal(roots[0].style.left,'0px');assert.equal(roots[2].style.left,'472px','collapse restores compact main path');
const toggleHost=new Element('main'),closed=[],toggleOpened=[];
window.LensCanvas(toggleHost,{id:'toggle',stages:[stage('visual')],revisits:[]},{},id=>{toggleOpened.push(id);toggleHost.frameBeside({left:650,top:0,right:1100,bottom:560});},{},id=>{closed.push(id);toggleHost.restoreCamera();});
const toggleWorld=toggleHost.children[1].children[0],startingView=toggleWorld.style.transform;
const clickMain=()=>toggleWorld.children.find(e=>e.className==='canvas-node').children[0].onclick();
clickMain();assert.equal(toggleOpened.length,1);assert.ok(toggleHost.getExpanded().includes('visual'));
clickMain();assert.equal(closed.length,1);assert.ok(!toggleHost.getExpanded().includes('visual'));assert.equal(toggleWorld.style.transform,startingView);
clickMain();assert.equal(toggleOpened.length,2);assert.ok(toggleHost.getExpanded().includes('visual'));
toggleHost.expandAll();const closesBefore=closed.length,opensBefore=toggleOpened.length;
clickMain();clickMain();
assert.equal(closed.length,closesBefore,'global tree mode never collapses on main click');
assert.equal(toggleOpened.length,opensBefore+2,'global tree main clicks open details');
assert.ok(toggleHost.getExpanded().includes('visual'));
toggleHost.resetView();clickMain();clickMain();
assert.equal(closed.length,closesBefore+1,'default view restores ordinary toggle mode');
