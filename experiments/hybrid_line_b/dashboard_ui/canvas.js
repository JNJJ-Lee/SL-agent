"use strict";
window.LensCanvas=function(host,run,images,openNode,toolNames,closeNode=()=>{}){
  if(host.disposeCanvas)host.disposeCanvas();
  host.replaceChildren();const node=(tag,cls,text)=>{const e=document.createElement(tag);e.className=cls||'';if(text!==undefined)e.textContent=text;return e;};
  const toolbar=node('div','canvas-toolbar'),viewport=node('div','canvas-viewport'),world=node('div','canvas-world');
  viewport.tabIndex=0;viewport.setAttribute('aria-label','调查画布；拖动平移，滚轮缩放');
  const controls=node('div','canvas-controls'),hint=node('span','muted','拖动画布 · 滚轮缩放 · ＋展开真实调查');
  toolbar.append(hint,controls);host.append(toolbar,viewport);viewport.append(world);
  const cache=window.LensCanvas.positions||(window.LensCanvas.positions=new Map()),saved=cache.get(run.id);
  let scale=saved?.scale||1,x=saved?.x??28,y=saved?.y??45,drag=null,allTreesMode=saved?.allTreesMode||false;const expanded=new Set(saved?.expanded||[]);let height=108;let minY=0,maxY=108;let layout=[],layoutWidth=1622;
  const label=node('span','','100%'),mini=node('div','canvas-mini');viewport.append(mini);
  function button(text,fn){const b=node('button','quiet-button',text);b.type='button';b.onclick=fn;return b;}
  function transform(){cache.set(run.id,{...cache.get(run.id),scale,x,y,allTreesMode,expanded:[...expanded]});world.style.transform=`translate(${x}px,${y}px) scale(${scale})`;label.textContent=Math.round(scale*100)+'%';world.classList.toggle('distant',scale<.55);}
  function zoom(next,cx=viewport.clientWidth/2,cy=viewport.clientHeight/2){next=Math.max(.08,Math.min(2.5,next));const ratio=next/scale;x=cx-(cx-x)*ratio;y=cy-(cy-y)*ratio;scale=next;transform();}
  function fit(){scale=Math.max(.08,Math.min(.78,(viewport.clientWidth-80)/layoutWidth,(viewport.clientHeight-160)/height));x=(viewport.clientWidth-layoutWidth*scale)/2;y=(viewport.clientHeight-height*scale)/2-minY*scale;transform();}
  controls.append(button('−',()=>zoom(scale/1.25)),label,button('＋',()=>zoom(scale*1.25)),button('适应全图',fit),button('100%',()=>zoom(1)),button('全部折叠',()=>{allTreesMode=false;expanded.clear();draw();fit();}));
  const groups=s=>{
    const map=new Map();(s.process||[]).forEach(e=>{const key=e.round?'回合 '+e.round:(e.status==='not_recorded'?'历史缺失':e.status==='not_run'?'本轮未执行':'程序记录');if(!map.has(key))map.set(key,[]);map.get(key).push(e);});return [...map];
  };
  const toggle=key=>{expanded.has(key)?expanded.delete(key):expanded.add(key);draw();};
  function unfold(stage){expanded.add(stage.id);groups(stage).forEach((_,i)=>expanded.add(stage.id+':group:'+i));}
  function investigate(stage){unfold(stage);draw();openNode(stage.id,stage.kind==='agent'?'rounds':'process');}
  function card(stage,index){const c=node('article','canvas-node');c.style.left=layout[index].root+'px';c.style.top='0px';
    const b=node('button','canvas-node-open');b.type='button';b.setAttribute('aria-label','查看 '+stage.title);
    b.append(node('small','',String(index+1).padStart(2,'0')+' · 主流程 · '+(stage.kind==='agent'?'LLM调查':'程序证据')),node('strong','',stage.title));
    b.onclick=()=>{if(allTreesMode){openNode(stage.id,stage.kind==='agent'?'rounds':'process');}else if(expanded.has(stage.id)){expanded.delete(stage.id);draw();closeNode(stage.id);}else investigate(stage);};c.append(b);
    const expand=button(expanded.has(stage.id)?'− 收起调查':'＋ 调查过程',()=>expanded.has(stage.id)?toggle(stage.id):investigate(stage));expand.setAttribute('aria-expanded',String(expanded.has(stage.id)));c.append(expand);return c;
  }
  function draw(){world.replaceChildren();minY=0;maxY=108;
    let cursorX=0;layout=run.stages.map(stage=>{const cols=expanded.has(stage.id)?Math.min(3,groups(stage).length):1;const span=206+Math.max(0,cols-1)*230;const cell={left:cursorX,root:cursorX+(span-206)/2,span};cursorX+=span+30;return cell;});layoutWidth=Math.max(206,cursorX-30);world.style.width=layoutWidth+'px';
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('width',String(layoutWidth));svg.classList.add('canvas-links');world.append(svg);
    function line(x1,y1,x2,y2,dashed=false){const p=document.createElementNS(svg.namespaceURI,'path');p.setAttribute('d',`M ${x1} ${y1} C ${x1} ${(y1+y2)/2}, ${x2} ${(y1+y2)/2}, ${x2} ${y2}`);p.setAttribute('fill','none');p.setAttribute('stroke','#91bccb');p.setAttribute('stroke-width','1.2');if(dashed)p.setAttribute('stroke-dasharray','4 5');svg.append(p);}
    run.stages.forEach((s,i)=>{if(i){const path=document.createElementNS(svg.namespaceURI,'path');path.setAttribute('d',`M ${layout[i-1].root+206} 45 L ${layout[i].root} 45`);path.setAttribute('stroke','#91bccb');path.setAttribute('stroke-width','1.2');svg.append(path);}world.append(card(s,i));
      if(!expanded.has(s.id))return;
      const direction=i%2?-1:1;
      const rows=groups(s),columnCount=Math.min(3,rows.length),pitch=230;
      const fanWidth=(columnCount-1)*pitch+206;
      const fanLeft=layout[i].left;
      let base=direction>0?210:-150;
      for(let rowIndex=0;rowIndex<rows.length;rowIndex+=3){
        const row=rows.slice(rowIndex,rowIndex+3);let rowDepth=100;
        row.forEach(([title,events],column)=>{
          const g=rowIndex+column,key=s.id+':group:'+g;
          const left=fanLeft+column*pitch+(columnCount-row.length)*pitch/2;
          const arc=Math.abs(column-(row.length-1)/2)*35;
          const cursor=base+direction*arc;
          const box=node('article','canvas-group');box.style.left=left+'px';box.style.top=cursor+'px';
          const b=button((expanded.has(key)?'− ':'＋ ')+title+' · '+events.length,()=>toggle(key));
          b.setAttribute('aria-expanded',String(expanded.has(key)));box.append(b);world.append(box);
          line(layout[i].root+103,direction>0?108:0,left+103,direction>0?cursor:cursor+44);
          if(expanded.has(key))events.forEach((event,j)=>{
            const top=direction>0?cursor+76+j*86:cursor-90-j*86;
            line(left+103,direction>0?cursor+44:cursor,left+103,direction>0?top:top+65);
            const child=node('button','canvas-branch'+(event.status==='rejected'?' rejected':''));child.type='button';
            child.style.left=left+'px';child.style.top=top+'px';
            child.append(node('strong','',toolNames[event.operation]||event.operation),node('small','',event.status==='not_recorded'?'未记录，不能推断':event.status));
            child.onclick=()=>openNode(s.id,'process',event.id);world.append(child);
            minY=Math.min(minY,top-20);maxY=Math.max(maxY,top+90);
          });
          rowDepth=Math.max(rowDepth,arc+90+(expanded.has(key)?events.length*86:0));
          minY=Math.min(minY,cursor-20);maxY=Math.max(maxY,cursor+65);
        });
        base+=direction*(rowDepth+90);
      }


    });
    (run.revisits||[]).forEach(r=>{const a=run.stages.findIndex(s=>s.id===r.from_node),b=run.stages.findIndex(s=>s.id===r.target);if(a>=0&&b>=0)line(layout[a].root+103,-30,layout[b].root+103,-30,true);});
    height=Math.max(108,maxY-minY);svg.setAttribute('height',String(maxY+50));world.style.height=height+'px';mini.replaceChildren(node('small','','定位'));
    run.stages.forEach((s,i)=>mini.append(button(s.title,()=>focus(s.id))));transform();
    if(host.onBranchesChanged)host.onBranchesChanged([...expanded]);
  }
  function focus(id){const i=run.stages.findIndex(s=>s.id===id);if(i<0)return;scale=1;x=viewport.clientWidth/2-layout[i].root-103;y=viewport.clientHeight/2-50;transform();}
  host.getExpanded=()=>[...expanded];host.focusNode=focus;host.openBranch=id=>{expanded.add(id);draw();focus(id);};
  host.showInvestigation=id=>{const stage=run.stages.find(s=>s.id===id);if(stage)investigate(stage);};
  host.expandAll=()=>{allTreesMode=true;run.stages.forEach(unfold);draw();fit();};
  host.frameBeside=rect=>{
    const current=cache.get(run.id);if(current.returnCamera)return;
    current.returnCamera={scale,x,y};
    const bounds=viewport.getBoundingClientRect(),w=viewport.clientWidth,h=viewport.clientHeight;
    const left=Math.max(0,Math.min(w,rect.left-bounds.left)),right=Math.max(0,Math.min(w,rect.right-bounds.left));
    const top=Math.max(0,Math.min(h,rect.top-bounds.top)),bottom=Math.max(0,Math.min(h,rect.bottom-bounds.top));
    const regions=[{x:0,y:0,w:left,h},{x:right,y:0,w:w-right,h},{x:0,y:0,w,h:top},{x:0,y:bottom,w,h:h-bottom}];
    const region=regions.filter(r=>r.w>80&&r.h>80).sort((a,b)=>b.w*b.h-a.w*a.h)[0];if(!region)return;
    scale=Math.min(.85,(region.w-40)/layoutWidth,(region.h-70)/108);
    x=region.x+(region.w-layoutWidth*scale)/2;y=region.y+(region.h-108*scale)/2;
    transform();
  };
  host.restoreCamera=()=>{const current=cache.get(run.id),prior=current?.returnCamera;if(!prior)return;({scale,x,y}=prior);delete current.returnCamera;transform();};
  host.resetView=()=>{allTreesMode=false;expanded.clear();draw();fit();};
  controls.append(button('默认视图',host.resetView));
  viewport.addEventListener('wheel',e=>{e.preventDefault();const r=viewport.getBoundingClientRect();zoom(scale*Math.exp(-e.deltaY*.0015),e.clientX-r.left,e.clientY-r.top);},{passive:false});
  viewport.addEventListener('selectstart',e=>e.preventDefault());
  viewport.addEventListener('dragstart',e=>e.preventDefault());
  viewport.addEventListener('pointerdown',e=>{if(e.target.closest('button'))return;drag={px:e.clientX,py:e.clientY,x,y};viewport.setPointerCapture(e.pointerId);});
  viewport.addEventListener('pointermove',e=>{if(!drag)return;x=drag.x+e.clientX-drag.px;y=drag.y+e.clientY-drag.py;transform();});
  viewport.addEventListener('pointerup',()=>{drag=null;});viewport.addEventListener('pointercancel',()=>{drag=null;});
  viewport.addEventListener('keydown',e=>{if(e.target!==viewport)return;const delta={ArrowLeft:[40,0],ArrowRight:[-40,0],ArrowUp:[0,40],ArrowDown:[0,-40]}[e.key];if(delta){e.preventDefault();x+=delta[0];y+=delta[1];transform();}});
  draw();if(!saved)requestAnimationFrame(fit);
  if(typeof ResizeObserver!=='undefined'){
    let lastWidth=viewport.clientWidth,lastHeight=viewport.clientHeight;
    const observer=new ResizeObserver(()=>{const w=viewport.clientWidth,h=viewport.clientHeight;if(w!==lastWidth||h!==lastHeight){x+=(w-lastWidth)/2;y+=(h-lastHeight)/2;lastWidth=w;lastHeight=h;transform();}});
    observer.observe(viewport);host.disposeCanvas=()=>observer.disconnect();
  }
};
