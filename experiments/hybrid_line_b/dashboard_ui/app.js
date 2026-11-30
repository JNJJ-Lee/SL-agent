"use strict";
(() => {
  const payload=JSON.parse(document.getElementById('dashboard-data').textContent);
  const DATA=payload.data,RELEASE=payload.release;
  const $=id=>document.getElementById(id);
  const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=String(text);return n;};
  const statusName={frozen_replay_verified:'冻结前景重跑一致',frozen_replay_different:'冻结前景重跑不同',fit_recorded:'已采集实际拟合',fit_failed:'拟合执行失败',verified:'输入已核验',reused:'复用核验产物',completed:'节点已结束',incomplete:'节点未完成',bounded_stop:'预算内未结束',not_run:'本次未执行',awaiting_calibration:'待校准'};
  const decisionName={selected:'已明确选择',reused:'明确沿用已有选择',deferred:'主动暂缓选择',incomplete:'尚未完成选择'};
  statusName.disabled='已暂停（本次不执行）';
  const decisionReasons={budget_exhausted:'调用或费用预算已用尽',tool_error:'工具执行失败',model_error:'模型请求或响应失败',evidence_insufficient:'证据不足',no_stitch_needed:'当前结构无需进一步拼接',investigation_complete:'本轮调查已完成',no_supported_candidate:'暂无得到支持的候选',reuse_previous:'沿用此前选择'};
  const tools={investigate_arc:'借其他弧段调查亮峰',investigate_peak:'调查亮峰与弧带',choose_partition:'选择分区或保留',inspect:'查看局部图',measure:'测量支持域',record_claim:'保存判断',stitch:'提出拼接',system:'提出系统',program_proposals:'读取程序候选',select:'保留或弃权',end_node:'结束节点',knowledge:'检索知识',read_evidence:'重新读取证据',apply_region:'修改区域',propose_region:'提出区域',set_active:'退出／恢复结构',split:'拆分结构',restore_version:'撤销修改',revisit:'回访上游'};
  Object.assign(tools,{measure_colour:'测量真实多波段颜色',compare_systems:'比较完整和删减系统',propose_global_system:'模型补提整体系统',explain_scene:'解释多个源的场景'});
  statusName.shadow_graded='已按规则评级';
  const ui={run:DATA.runs.find(r=>r.recommended&&r.case==='C104')||DATA.runs.find(r=>r.recommended)||DATA.runs.filter(r=>r.target==='reference_guided_whole_chain'&&r.case==='C104').slice(-1)[0]||DATA.runs.find(r=>r.dataset==='node_workflow'&&r.name==='C104_r2')||DATA.runs[DATA.runs.length-1],view:location.hash==='#backend'?'detail':'canvas',mode:'overview',node:'visual',tabs:{},allImages:new Set(),search:'',maskSubject:'all',maskScope:'local',maskMode:'outline'};
  const date=s=>s?new Date(s).toLocaleString('zh-CN',{hour12:false}):'未记录';
  ui.historyOpen=new Set();
  const number=(v,n=0)=>Number(v||0).toLocaleString('zh-CN',{maximumFractionDigits:n,minimumFractionDigits:n});
  function chronologicalHistory(runs){return runs.slice().sort((a,b)=>{const x=a.timeline?.sort_epoch,y=b.timeline?.sort_epoch;return (Number.isFinite(y)?y:-Infinity)-(Number.isFinite(x)?x:-Infinity)||a.id.localeCompare(b.id);});}
  function runTime(r){const t=r.timeline;if(!t?.first_at)return '时间未记录';const d=new Date(t.first_at);if(!Number.isFinite(d.getTime()))return '时间未记录';return (t.source==='recorded_operations'?'操作记录 ':'文件时间 ')+d.toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false})+' 北京时间';}
  const batchNames={scoped_handoff_retry_20261126:'逐像接口修复 · 最终验证',scoped_handoff_20261126:'逐像接口修复 · 首次运行',closure_batch_v2_20261126:'旧版显式收尾 · 验证',closure_batch_retry_20261126:'旧版显式收尾 · 开发',closure_batch_20261126:'连接失败记录',joint_arc_20261126:'跨弧段调查',arc_deblend_20261126:'早期亮峰分离',node_workflow:'早期完整节点'};
  function button(text,cls,fn){const b=el('button',cls,text);b.type='button';b.addEventListener('click',fn);return b;}
  $('human-edit').onclick=()=>{if(ui.run)window.open('http://127.0.0.1:8769/?run='+encodeURIComponent(ui.run.id),'_blank','noopener');};
  function imageCard(ref){
    const b=button('','image-card',()=>openImage(ref));b.setAttribute('aria-label','放大 '+ref.label);
    const wrap=el('div','image-wrap'),img=el('img');img.src=DATA.images[ref.image_id].src;img.alt=ref.label;img.loading='lazy';
    wrap.append(img,el('span','image-tag',ref.exposure_status==='unknown'?'响应未确认':ref.seen_by_model?'模型实际输入':'程序产物 · 模型未见'));
    const cap=el('figcaption');cap.append(el('strong','',ref.label),el('small','',ref.caption));b.append(wrap,cap);return b;
  }
  const moduleInfo={
 input:['拿到同一张天空照片和噪声说明书。','核验原始VIS_FLUX/VIS_RMS、原生坐标及输入绑定。','原始FITS、输入清单','已核验观测与哈希绑定','pipeline/run.py inputs；input_binding.json'],
 foreground:['先估计大星系有多亮，看看它遮住了什么。','传统前景拟合与扣光；当前样本复用核验缓存，缺失重试不能补造。','原始像素、RMS、传统模型来源','前景模型、残差与可用审核记录','prepare.py；foreground_recording.py'],
 visual:['看看哪些亮条值得再放大检查。','旧网络给初始结构，LLM按需查看、测量并提出有版本的区域修订。','原始视图、初始Mask、当前证据','候选结构版本、判断与未决','pipeline/tools.py；pipeline/state.py'],
 stitch:['检查几块亮条是不是同一条被切开的东西。','程序维护精确像素并集；LLM提出竞争同一像归属，不把排名当确认。','当前结构及几何/图像证据','同一像候选与竞争分组','pipeline/tools.py stitch；AtomEngine'],
 system:['想想哪些像可能属于同一个透镜故事。','比较同一像与系统假设、普通星系等竞争解释，允许不选。','结构、像候选、测量和不确定性','系统候选、保留或弃权','pipeline/tools.py system；pipeline/run.py'],
 review:['查看本次是否执行独立争议复核。','当前新运行暂停此LLM节点，上游工具校验与回访保留；旧记录按实际执行显示。','历史运行的判断与证据','历史复核或本次暂停标记','joint_arc/run.py；science_tools.py review_enabled'],
 grade:['把找到的线索整理好，不能随便打分。','保存结构化评级输入；ABC尚未校准，节点结束不等于科学正确。','首选系统、Mask版本、未决问题','grading_input.json；ABC仍待校准','pipeline/run.py orchestrate']};
  function guide(s){const m=moduleInfo[s.id],box=el('section','module-guide');if(!m)return box;
    box.append(el('h3','','所属模块 · '+s.title),el('p','',m[0]));const d=el('details');d.append(el('summary','','作用、原理与数据流'));
    [['作用与专业原理',m[1]],['输入数据',m[2]],['输出结果',m[3]],['技术实现',m[4]],['关联角色与工具',s.kind==='agent'?'同一DeepSeek服务的分节点职责；程序维护状态与工具结果。':'程序节点；本页不执行拟合或网络。'],['执行过程与判断依据',s.summary],['实现与运行状态',(statusName[s.status]||s.status)+'；本页为只读记录浏览，展开不是执行。'],['日志和历史','下方调查过程 / 程序过程保留真实来源、回合与返回；未知或未记录保持缺失。']].forEach(([k,v])=>d.append(el('h3','',k),el('p','',v)));box.append(d);return box;}
  function renderNodeNav(){const nav=$('node-nav');nav.replaceChildren();const query=$('node-search').value.toLowerCase();(ui.run?.stages||[]).forEach(s=>{const matches=s.title.toLowerCase().includes(query)||(s.process||[]).some(e=>(tools[e.operation]||e.operation||'').toLowerCase().includes(query));if(!matches)return;const b=button('',s.id===ui.node?'selected':'',()=>{ui.node=s.id;ui.view='canvas';closeSidebar();render();$('investigation-canvas').focusNode(s.id);});b.append(el('span','',s.title),el('small','',(statusName[s.status]||s.status)+(($('investigation-canvas').getExpanded?.()||[]).includes(s.id)?' · 分支已展开':'')));nav.append(b);});}
  function gradeBrief(run){
    const view=run.stages?.find(s=>s.id==='grade')?.grade_display;if(!view)return '';
    const expert=view.official_grade?.status==='loaded'?view.official_grade.grade:'未载入';
    const ours=({mixed:'候选等级不同',insufficient:'证据不足',not_graded:'未评级'}[view.shadow_grade]||view.shadow_grade||'未评级');
    return '专家 '+expert+' · B线 '+ours;
  }
  function renderSidebar(){
    const nav=$('run-list');nav.replaceChildren();
    nav.append(el('p','reading-note','先看“建议先看”的本轮记录。调试历史按时间从新到旧；时间统一为北京时间。“文件时间”不是精确运行起止。'));
    const groups=new Map();DATA.runs.forEach(r=>{if(ui.search&&!(`${r.case} ${r.name} ${r.protocol} ${r.original_name||''}`).toLowerCase().includes(ui.search.toLowerCase()))return;const key=r.original_name||r.case;if(!groups.has(key))groups.set(key,[]);groups.get(key).push(r);});
    const runButton=r=>{const b=button('',`run-button ${ui.run?.id===r.id?'active':''}`,()=>{ui.run=r;ui.mode='overview';closeDrawer();ui.maskSubject='all';ui.allImages.clear();document.body.classList.remove('sidebar-open');render();});
      b.setAttribute('aria-label','打开运行 '+r.dataset+' '+r.name);b.title=r.timeline?.note||'时间未记录';const text=el('div');text.append(el('span','',(r.recommended?'建议先看 · ':'调试历史 · ')+r.name.split('_').slice(1).join('_')),el('div','run-meta',runTime(r)),el('div','run-meta',batchNames[r.dataset]||r.dataset),el('div','run-meta',r.workflow_completed?'节点已结束；不代表科学正确':'未完整结束；保留真实中断'));if(gradeBrief(r))text.append(el('div','run-meta',gradeBrief(r)));b.append(text,el('span','run-dot'));return b;};
    const ordered=[...groups].sort(([a],[b])=>['C104','C030','C048','C250','C006'].indexOf(a)-['C104','C030','C048','C250','C006'].indexOf(b));
    const older=el('details','run-history');older.append(el('summary','','其他历史样本'));
    ordered.forEach(([caseId,runs])=>{const group=el('div','sample-group');group.append(el('div','sample-heading',caseId));
      const recommended=runs.find(r=>r.recommended);if(recommended)group.append(runButton(recommended));
      const history=runs.filter(r=>!r.recommended);if(history.length){const d=el('details','run-history');d.open=Boolean(ui.search)||ui.historyOpen.has(caseId);d.append(el('summary','',`调试历史（${history.length}次，新→旧）`));chronologicalHistory(history).forEach(r=>d.append(runButton(r)));d.addEventListener('toggle',()=>{d.open?ui.historyOpen.add(caseId):ui.historyOpen.delete(caseId);});group.append(d);}
      (recommended||ui.search?nav:older).append(group);
    });if(older.children.length>1)nav.append(older);if(!groups.size)nav.append(el('p','muted','没有匹配的运行。'));
  }
  function render(){
    document.body.classList.toggle('canvas-shell',ui.view==='canvas');
    const route=ui.view==='canvas'?'#canvas':'#backend';if(location.hash!==route)location.hash=route;
    syncSidebar();renderSidebar();renderNodeNav();const r=ui.run;if(!r){$('run-title').textContent='暂无运行记录';$('content').replaceChildren(el('p','no-data','完成一次实验后，批准同步即可在这里浏览。'));return;}
    $('canvas-sample-title').textContent=r.case+' · '+(r.target==='human_guidance'?'人工辅助版本':r.recommended?'推荐结果':'历史调试')+'（'+r.name.split('_').slice(1).join('_')+'）';
    $('canvas-sample-meta').textContent=runTime(r)+' · '+(batchNames[r.dataset]||r.dataset)+' · '+(r.reading_guide?r.reading_guide.result+' '+r.reading_guide.problem:'原生300 × 300 · Mask V'+String(r.version).padStart(4,'0'));
    $('run-title').textContent=(r.target==='human_guidance'?'人工辅助 · ':'')+(r.original_name||r.case)+' / '+r.name.split('_').slice(1).join('_');$('run-state').textContent=(r.workflow_completed?'本次调查节点已结束':'未完整结束 · 请查看调用记录')+(gradeBrief(r)?' · '+gradeBrief(r):'');
    $('run-subtitle').textContent='实跑协议 '+r.protocol.slice(0,12)+' · '+(r.sealed?'预测已封存':'未封存记录')+' · 原生300 × 300像素';
    $('metrics').replaceChildren();[['7','流程节点'],[number(r.stats.calls),'模型调用'],['V'+String(r.version).padStart(4,'0'),'当前Mask'],['¥'+number(r.stats.cost_rmb,2),'本次估算费用']].forEach(([v,k])=>{const m=el('div','metric');m.append(el('strong','',v),el('span','',k));$('metrics').append(m);});
    $('canvas-section').hidden=ui.view!=='canvas';$('detail-section').hidden=ui.view==='canvas';$('content').hidden=ui.view==='canvas';
    $('canvas-view').classList.toggle('selected',ui.view==='canvas');$('detail-view').classList.toggle('selected',ui.view==='detail');
    if(ui.view==='canvas'){window.LensCanvas($('investigation-canvas'),r,DATA.images,openDrawer,tools,id=>{if(ui.node===id)closeDrawer();});$('investigation-canvas').onBranchesChanged=keys=>{renderNodeNav();};}else if($('investigation-canvas').disposeCanvas){$('investigation-canvas').disposeCanvas();$('investigation-canvas').disposeCanvas=null;}
    if(!$('node-drawer').hidden){$('drawer-content').replaceChildren(nodePanel(r.stages.find(s=>s.id===ui.node)));frameDrawer();}
    $('version-short').textContent='展示 '+RELEASE.fingerprint.slice(0,7);$('generated').textContent='本地快照 · '+date(DATA.generated_at);
    $('compact').classList.toggle('selected',ui.mode==='overview');$('compact').setAttribute('aria-pressed',String(ui.mode==='overview'));
    $('expand').classList.toggle('selected',ui.mode==='all');$('expand').setAttribute('aria-pressed',String(ui.mode==='all'));
    $('flow').replaceChildren();r.stages.forEach((s,i)=>{
      const b=button('',`flow-card ${ui.mode==='node'&&ui.node===s.id?'active':''}`,()=>{ui.node=s.id;ui.mode='node';render();$('content').scrollIntoView({behavior:'smooth',block:'start'});});b.setAttribute('aria-label','打开节点 '+s.title);
      const thumb=el('div','flow-preview');if(s.poster){const img=el('img');img.src=DATA.images[s.poster.image_id].src;img.alt=s.title+'缩略图';img.loading='lazy';thumb.append(img);}else thumb.append(el('span','flow-placeholder',s.id==='grade'?'—':'◇'));
      const cap=el('div','flow-caption');cap.append(el('div','flow-number',String(i+1).padStart(2,'0')),el('div','flow-title',s.title),el('span','flow-status',statusName[s.status]||s.status));b.append(thumb,cap);$('flow').append(b);
    });
    const content=$('content');content.replaceChildren();
    if(ui.mode==='overview')renderOverview(content);
    else if(ui.mode==='reference')renderReference(content);
    else if(ui.mode==='all')r.stages.forEach((s,i)=>{const d=el('details','all-node');d.open=true;d.append(el('summary','',String(i+1).padStart(2,'0')+'  '+s.title+' · '+(statusName[s.status]||s.status)),nodePanel(s));content.append(d);});
    else content.append(nodePanel(r.stages.find(s=>s.id===ui.node)));
  }
  function renderOverview(target){
    const grid=el('div','overview-summary'),result=el('section','panel'),next=el('section','panel');
    result.append(el('h3','','本次留下了什么'));const stitches=ui.run.stages.find(s=>s.id==='stitch');const count=stitches.rounds.reduce((n,r)=>n+r.actions.filter(a=>a.name==='stitch'&&a.result?.status!=='rejected').length,0);
    result.append(el('p','',ui.run.version==null?'没有保存结构状态；请查看实际完成情况与错误记录。':`Mask版本为V${String(ui.run.version).padStart(4,'0')}；${ui.run.version===0?'保留旧识别像素，未发生区域修改。':'存在区域修改，请展开结构识别查看版本。'}实际提交${count}个拼接提案，保留${ui.run.selected.length}个首选系统；正式ABC尚未产生。`));
    if(ui.run.target==='local_deblend_only')result.append(el('p','note','本次是亮峰局部分离实验：7例完成调查，全部保留原Mask，尚未解决C104混合亮斑。可在“结构识别 → 调查过程”查看Q分区图；人工对照页另列未采用方案。后续拼接/组合只有程序重建，没有本批LLM科学选择。'));
    if(ui.run.target==='reference_guided_whole_chain')result.append(el('p','note','本批：先提出初步拼接/系统假设，再借其他弧段调查待查结构，随后更新拼接/组合并复核。展开各节点调查过程查看初步和最终回合；参照同源性未确认，完成不等于准确。'));
    if(ui.run.case_note)result.append(el('p','note',ui.run.case_note));
    if(ui.run.reading_guide){const g=ui.run.reading_guide;result.prepend(el('p','plain-result',g.result+' '+g.problem));}
    next.append(el('h3','','建议这样看'),el('p','','先点“前景处理”比较模型与残差，再看“结构识别”的局部图。“调查过程”按回合展示模型真正收到的图和每次操作。人工参考在右上角单独查看。'));
    grid.append(result,next);target.append(grid,el('p','note',ui.run.warning+' 页面仅回放已有记录；不会重新运行前景、网络或模型。'));
  }
  function nodePanel(s){
    const globalStudy=s.global_consensus_study;
    const panel=el('section','panel');const head=el('div','panel-header'),title=el('div','panel-title');title.append(el('span','panel-index',String(ui.run.stages.indexOf(s)+1).padStart(2,'0')),el('h2','',s.title));head.append(title,el('span','pill',statusName[s.status]||s.status));panel.append(head,guide(s));
    if(s.target_review){const study=s.target_review,box=el('section','foreground-story selection-story');box.append(el('h3','','本次位置/前景/构型补查（非旧模型结果）'),el('p','note',study.note));if(study.image)box.append(imageCard(study.image));const link=el('a','','查看四个问题的处理与未解决项');link.href=study.report_uri;link.target='_blank';box.append(link);panel.append(box);}
    if(globalStudy){const box=el('section','foreground-story selection-story');box.append(el('h3','','整体构型程序检验 · 0次新LLM'),el('p','',globalStudy.note));const grid=el('div','image-grid');globalStudy.candidates.slice(0,2).forEach(q=>{if(q.image)grid.append(imageCard(q.image));});box.append(grid);const link=el('a','','查看本例全部构型候选与原生Mask');link.href=globalStudy.report_uri;link.target='_blank';link.rel='noopener';box.append(link);panel.append(box);}
    if(s.selection_summary?.global_comparison){const audit=s.selection_summary.global_comparison,box=el('section','foreground-story');box.append(el('h3','','整体方案比较状态'),el('p','',({comparison_pending:'仍有完整方案未完成比较，已有选择保留。',uncertainty_used_as_rejection:'以不确定性作为拒绝理由，科学排除依据仍不足。',explicitly_compared:'已显式比较；不代表物理确认或答案正确。'}[audit.status]||audit.status)),el('p','note',`待处置：${(audit.missing||[]).join(', ')||'无'}；缺完整/子集比较：${(audit.missing_pairwise_comparison||[]).join(', ')||'无'}`));panel.append(box);}
    if(s.offline_shape_study){const study=s.offline_shape_study,box=el('section','foreground-story selection-story');box.append(el('h3','','事后亮斑形状试验（0次LLM，非旧运行步骤）'),el('p','note',study.source),el('p','note',study.limitation));box.append(imageCard(study.image));study.candidates.forEach(q=>box.append(el('p','note',`${q.id}：亮斑候选 ${q.counts.compact} 像素，剩余支持 ${q.counts.arc} 像素；新增恢复候选 ${q.counts.recovery['3.0']} 像素。两块均保留。`)));const link=el('a','','查看原图、条件扣除与合成亮结对照');link.href=study.report_uri;link.target='_blank';link.rel='noopener';box.append(link);panel.append(box);}
    if(s.offline_attachment_study){const study=s.offline_attachment_study,box=el('section','foreground-story selection-story');box.append(el('h3','','事后连接部分调查（0次LLM，未解决托架）'),el('p','note',study.source),el('p','',study.conclusion),imageCard(study.image));study.candidates.forEach(q=>box.append(el('p','note',`${q.method==='morphology_only'?'仅按形态':'偏离且弱信号'} · ${q.width_psf} PSF半宽：亮斑 ${q.counts.compact}，附着部分 ${q.counts.attachment}，保留 ${q.counts.kept} 像素；全部单独保存。`)));const link=el('a','','查看全部范围、信号测量与误切对照');link.href=study.report_uri;link.target='_blank';link.rel='noopener';box.append(link);panel.append(box);}
    if(s.id==='foreground'&&s.foreground_story){const story=s.foreground_story,box=el('section','foreground-story');box.append(el('h3','',story.is_reused_audit?'复用既有冻结前景核验（本批未重新拟合）':story.is_replay?'后补核验：按冻结配置从原始FITS重跑':story.mode==='cached_final_only'?'本轮没重新拟合，只拿了以前的最终图':'实际保存的前景拟合过程'),el('p','',story.is_replay?s.summary:story.explanation));
      if(story.mode==='cached_final_only')box.append(el('p','note','历史尝试次数：不知道。中间调整图：没有保存。不能从一张残差图判断“一次成功”。'),el('p','note',story.next_recording));
      else {story.steps.forEach((step,i)=>{const d=el('details','fit-step');d.append(el('summary','',`候选${i+1} · ${step.id} · ${step.numerical_success?'计算完成，待质检':'失败或仅预览'}`),el('p','note','方法：'+step.method+'；中心：'+JSON.stringify(step.center)+'；阶段：'+step.stage));const source=s.process.find(p=>p.result?.candidate_id===step.id);const gallery=el('div','gallery');(source?.images||[]).forEach(im=>gallery.append(imageCard(im)));d.append(gallery);if(step.reason)d.append(el('p','note','未参与选择的原因：'+step.reason));box.append(d);});box.append(el('p','note','最终采用方法：'+(story.final_method||'未记录')+'。计算完成不等于科学上合格；没有通过记录时仍标待质检。'));}panel.append(box);}
    if(s.upstream_selection_summary){const upstream=s.upstream_selection_summary,box=el('section','foreground-story');box.append(el('h3','','上游拼接怎样交接？'),el('p','',`当前版本：${decisionName[upstream.outcome]||({selected:'已提交选择',abstained:'已提交空选择',not_submitted:'未提交最终选择',incomplete:'尚未完成选择'}[upstream.status]||upstream.status)}。`),el('p','note','系统组合可以继续探索已登记的像假设；未被上游选中的假设仍是候选，不能算上游已认可。'));panel.append(box);}
    if(s.selection_summary){const result=s.selection_summary,box=el('section','foreground-story selection-story');box.append(el('h3','','最后实际选择与收尾'));
      if(result.status==='not_submitted'){box.append(el('p','','没有提交最终选择。即使提出过候选、写过认可文字，也不能算已经选中。'));if(s.summary)box.append(el('p','note','历史节点结束说明（仅作上下文，未记录未选择的原因）：'+s.summary));}
      else if(result.status==='incomplete')box.append(el('p','',result.actor==='program'?'程序中断：本节点未完成选择；这不是模型主动弃选。':'本节点尚未完成选择，不能当成主动暂缓或空选择。'));
      else if(result.status==='abstained')box.append(el('p','',result.outcome==='deferred'?'模型明确暂缓选择：这一步暂不选任何方案。':'明确提交了空选择：这一步暂不选任何方案。'));
      else {const rows=s.id==='stitch'?(result.merge_proposals||result.selected):result.selected;box.append(el('p','',s.id==='stitch'?`保留 ${rows.length} 个拼接候选；单结构不计作拼接方案。`:`明确保留 ${rows.length} 个方案。多个方案并列保留，没有记录唯一赢家。`));rows.forEach((row,i)=>{const d=el('details','fit-step');d.append(el('summary','',`${s.id==='stitch'?'拼接候选':'方案'}${i+1}：${row.label}`));if(row.image)d.append(imageCard(row.image));d.append(el('p','note','记录编号：'+row.id));box.append(d);});
        if(s.id==='stitch'&&result.standalone_preserved?.length)box.append(el('p','note','保持单结构：'+result.standalone_preserved.map(row=>row.label).join('、')+'；不另列拼接方案，保留不表示确认属于透镜。'));
        if(s.id==='stitch'&&result.separate_alternatives?.length)box.append(el('p','note','分开保留的竞争解释：'+result.separate_alternatives.map(row=>row.label).join('、')+'；与相应合并候选竞争，不是额外拼接方案。'));
      }
      if(result.outcome)box.append(el('p','note','本次决定：'+(decisionName[result.outcome]||result.outcome)+'；记录者：'+(result.actor==='program'?'程序':'模型')));
      if(result.operational_explanation)box.append(el('p','note',result.operational_explanation));
      if(result.reason_codes?.length)box.append(el('p','note','已保存原因：'+result.reason_codes.map(code=>(decisionReasons[code]||'原因代码')+'（'+code+'）').join('；')));
      if(result.validation_warnings?.length){const warnings=el('section','fit-step');warnings.append(el('h4','','校验提醒'),el('p','note',result.status==='selected'?'已接受选择仍有效；下面的语义提醒不撤销已保留方案。':'以下为已保存的校验提醒，请结合本节点收尾状态阅读。'));result.validation_warnings.forEach(warning=>warnings.append(el('p','note',warning)));box.append(warnings);}
      if(result.image_dispositions?.length){const declared=el('section','fit-step');declared.append(el('h4','','模型逐像声明'),el('p','note','以下为模型声明的逐像语义，不代替上方已选清单，也不是程序验证结论。'));result.image_dispositions.forEach(row=>declared.append(el('p','',row.image_id+'：'+({single_independent:'单独保留的独立像',assembled_complete:'已拼接完整的像',unresolved:'尚未确定怎样处置'}[row.disposition]||row.disposition)+'；理由：'+row.reason)));box.append(declared);}
      if(result.support_facts?.length){const facts=el('section','fit-step');facts.append(el('h4','','程序结构支持事实'),el('p','note','只说明当前登记的结构成员；单结构不自动证明独立，多结构不自动证明拼接完整。'));result.support_facts.forEach(row=>facts.append(el('p','',row.image_id+'：'+({single_structure:'单结构支持',multi_structure:'多结构支持'}[row.support_kind]||row.support_kind)+' ['+(row.structures||[]).join(' + ')+']')));box.append(facts);}
      if(result.decision_drafts?.length){const drafts=el('details','raw');drafts.append(el('summary','',`未通过校验的收尾草稿（${result.decision_drafts.length}次，不是最终选择）`));result.decision_drafts.forEach((draft,i)=>{const entry=el('section','fit-step');entry.append(el('h4','',`草稿${i+1}`),el('p','note','可解析候选编号（尚未收尾）：'+((draft.valid_ids||[]).join('、')||'无')),el('p','note','无效或未知编号：'+((draft.invalid_ids||[]).join('、')||'未记录')));entry.append(el('pre','',JSON.stringify(draft,null,2)));drafts.append(entry);});box.append(drafts);}
      if(s.id==='system'&&result.upstream_policy)box.append(el('p','note','本次交接方式：'+({selected_or_reused:'使用上游明确保留的像方案',exploratory:'探索未获上游明确保留的候选；须结合模型理由审查',none:'未交接已选系统'}[result.upstream_policy]||result.upstream_policy)));
      box.append(el('p','note',s.id==='stitch'?'一组方括号表示暂时拼成同一个像的结构；不同方案可能互相竞争。':'每组方括号表示一个像；方括号之间的＋表示把这些像放进一个系统。例如 [S1 + S2] + [S3]。'));
      if(result.reason){const why=el('details','raw');why.append(el('summary','',result.actor==='program'?'查看程序保存的中断说明':'查看模型保存的选择理由'),el('p','',result.reason));box.append(why);}box.append(el('p','note',`${result.source==='node_decision'?'此处读取当前版本的显式节点决定':'此处只读已接受的select操作'}；最后记录阶段：${result.phase_directories.join('、')||'未执行'}。保留不等于物理确认。`));panel.append(box);}
    const tab=ui.tabs[s.id]||'images',tabs=el('div','node-tabs');[['images','图像'],['rounds','调查过程'],['process','程序过程'],['judgements','判断与未决']].forEach(([id,label])=>tabs.append(button(label,tab===id?'active':'',()=>{ui.tabs[s.id]=id;if(ui.view==='canvas')openDrawer(s.id);else render();})));panel.append(tabs);
    if(tab==='images'){
      if(s.scene_explanations?.length){const scene=el('section','fit-step');scene.append(el('h3','','同一前景下的场景解释'));s.scene_explanations.forEach(r=>scene.append(el('p','',(r.systems||[]).join(' + ')+'：'+r.reason+'；不同源平面未获确认。')));panel.append(scene);}
      panel.append(el('p','node-description',s.summary.length>180?s.summary.slice(0,180)+'…':s.summary));
      if(s.summary.length>180)panel.append(button('查看完整判断 →','inline-link',()=>{ui.tabs[s.id]='judgements';render();}));
      if(s.mask_inspector)panel.append(maskInspector(s.mask_inspector));
      if(s.images.length){const gallery=el('div','gallery');const shown=ui.allImages.has(s.id)?s.images:s.images.slice(0,3);shown.forEach(im=>gallery.append(imageCard(im)));panel.append(gallery);if(s.images.length>3){const actions=el('div','gallery-actions');actions.append(button(ui.allImages.has(s.id)?'收起图像':`查看全部 ${s.images.length} 张图像`,'quiet-button',()=>{ui.allImages.has(s.id)?ui.allImages.delete(s.id):ui.allImages.add(s.id);render();}));panel.append(actions);}}
      else {const empty=el('div','empty-state');empty.append(el('strong','',s.id==='grade'?'评级结果与证据解释':'本节点没有新增图像'),el('p','',s.id==='grade'?'下方分别显示专家目录参考和B线结果；规则回放仍待独立校准。':'图像缺失不会用其他节点的图冒充。可查看调查过程或判断记录。'));panel.append(empty);}
      if(s.id==='grade'){
        if(s.grade){panel.append(el('p','note','首选系统：'+(s.grade.preferred_systems.length?s.grade.preferred_systems.join('、'):'没有保留的非空方案')+'。证据输入状态：'+s.grade.status));}
        const view=s.grade_display,box=el('section','grade-dual-card');
        if(view){const official=view.official_grade||{},ours=view.shadow_grade||'not_graded';
          box.append(el('h3','','两套评级并列显示'));
          const table=el('div','grade-pair');
          const officialCell=el('div','grade-cell official'),shadowCell=el('div','grade-cell shadow');
          officialCell.append(el('span','grade-label','正式/专家等级'),el('strong','grade-value',official.status==='loaded'?official.grade:'未载入'),el('small','',official.status==='loaded'?'专家目录参考；预测封存后读取':'当前输入未绑定正式等级'));
          const gradeName=g=>({mixed:'候选等级不同',insufficient:'证据不足',not_graded:'未评级'}[g]||g);
          shadowCell.append(el('span','grade-label','B线独立评级'),el('strong','grade-value',gradeName(ours)),el('small','',s.shadow_grade?.reason||'尚未生成B线评级'));
          table.append(officialCell,shadowCell);
          box.append(table,el('p','note',s.shadow_grade?.post_run_correction?'使用本轮真实LLM选择；评级在运行后按实际前景成功状态重新核验，未重新选择H，尚未独立校准。':s.shadow_grade?.same_run?'两套结果互不覆盖。本轮LLM已选H直接进入真实像素测量和已有规则评级；尚未独立校准。':'两套结果互不覆盖。B线按当前已选H的像素回放已有规则，尚未独立校准；并非新的LLM选择结果。'));
          box.append(el('p','note','对照：'+({agree:'一致',disagree:'不同',unknown:'暂不可比较'}[view.comparison]||'暂不可比较')));
          const rawBands=s.shadow_grade?.raw_band_availability?.raw_flux_bands;
          if(rawBands)box.append(el('p','note','原始FITS波段：'+Object.keys(rawBands).join(' / ')+'；这份旧B线运行只消费VIS，逐结构颜色尚未测量。'));
          if(s.shadow_grade?.same_run||s.shadow_grade?.post_run_correction){const bands=s.shadow_grade.raw_band_availability?.bands||{};box.append(el('p','note','本轮真实波段：'+Object.entries(bands).map(([b,v])=>b+' '+(v.status==='available'?'可用':v.reason||'不可用')).join(' / ')+'。逐H颜色测量状态保存在各H规则证据中。'));}
          (s.shadow_grade?.per_hypothesis||[]).forEach(h=>{const detail=el('details','raw'),blocks={no_independent_model_positive_support:'没有独立传统前景扣除对照的正支持',no_measured_high_confidence_corroboration:'高置信度实测佐证不足',no_lens_specific_geometry_anchor:'缺少透镜特异几何锚点',strong_same_source_colour_conflict:'该同源假设存在可靠颜色冲突'};detail.append(el('summary','',h.system_id+' · '+gradeName(h.grade)),el('p','',({A:'已有规则给出高确信透镜解释；仍是未校准回放。',B:'该H有透镜形态支持，但高确信证据链未齐。',C:'该H仍属可能透镜，解释或测量区分力不足。',X:'这个H未获透镜支持；不表示整个样本已被排除。'}[h.grade]||'证据不足。')),el('p','note','原规则理由：'+h.rationale));if(h.primary_A_blocks?.length)detail.append(el('p','note','已有规则记录的限制：'+h.primary_A_blocks.map(k=>blocks[k]||k).join('、')));if(h.evidence_uri){const link=el('a','','完整规则条件、知识来源与真实测量');link.href=h.evidence_uri;link.target='_blank';detail.append(link);}box.append(detail);});
          if(s.shadow_grade?.missing_evidence?.length)box.append(el('p','note','尚缺：'+s.shadow_grade.missing_evidence.join('、')));
        }else box.append(el('h3','','评级尚未生成'),el('p','note','正式等级未载入；B线独立评级尚未运行。'));
        panel.append(box);
      }
      panel.append(el('p','note','点击图片可放大、缩小或按100%查看。图上的像素与标记来自真实产物；“模型实际输入”表示该PNG确实出现在请求中。'));
    }else if(tab==='process'){
      panel.append(el('p','note','按原始记录整理。未记录的步骤不会用最终图推断；本页生成不代表重跑。'));
      (s.process||[]).forEach(row=>{const d=el('details','round');d.id='event-'+row.id;d.open=row.id===ui.event||row.status==='not_recorded';d.append(el('summary','',(tools[row.operation]||row.operation)+' · '+(row.status==='not_recorded'?'未记录':row.status)));const body=el('div','round-content');body.append(el('p','muted','来源：'+(row.source||'历史无过程文件')));if(row.images?.length){const gallery=el('div','gallery');row.images.forEach(image=>gallery.append(imageCard(image)));body.append(gallery);}body.append(el('pre','process-json',JSON.stringify({arguments:row.arguments,result:row.result,execution:row.execution},null,2)));d.append(body);panel.append(d);});
    }else if(tab==='rounds'){
      if(!s.rounds.length)panel.append(el('p','empty-state',s.kind==='program'?'程序输入或产物节点，本轮没有独立LLM会话。':'本节点没有模型调用记录。'));
      s.rounds.forEach((r,i)=>{const d=el('details','round');d.open=i===0;const summary=el('summary');summary.append(el('span','',`第 ${r.number} 回合 · ${r.actions.map(a=>tools[a.name]||a.name).join(' / ')||'未取得有效工具回应'}`),el('span','muted',`${r.images.length}张实际输入图`));d.append(summary);const body=el('div','round-content');body.append(el('div','round-meta',`${r.attempt} · ${number(r.metadata.usage?.prompt_tokens)}输入token · ¥${number(r.metadata.estimated_cost_rmb,3)}`));
        const gallery=el('div','gallery');r.images.forEach(im=>gallery.append(imageCard(im)));body.append(gallery);if(r.text)body.append(el('p','node-description',r.text));
        r.actions.forEach(a=>{const action=el('div','action'),heading=el('div','action-title');heading.append(el('span','',tools[a.name]||a.name),el('span','action-status',a.result?.status==='rejected'?'操作被拒绝':a.result?.status||'已记录'));action.append(heading);let args={};try{args=JSON.parse(a.arguments||'{}');}catch{}const prose=args.claim||args.reason||args.query||'';if(prose)action.append(el('p','',prose));if(a.result?.error)action.append(el('p','note',a.result.error));const raw=el('details','raw');raw.append(el('summary','','展开参数与工具返回'),el('pre','',JSON.stringify({arguments:args,result:a.result},null,2)));action.append(raw);body.append(action);});d.append(body);panel.append(d);
      });
    }else{
      const final=el('details','raw');final.open=true;final.append(el('summary','','节点结束说明'),el('p','node-description',s.summary));panel.append(final,el('h3','','当前版本保存的判断'));
      const current=s.claims.filter(c=>!c.historical),history=s.claims.filter(c=>c.historical);
      if(!current.length)panel.append(el('p','node-description','当前版本没有成功保存的逐条判断；可在调查过程检查被拒绝或未保存的内容。'));
      const claimRow=c=>{const row=el('div','claim');row.append(el('div','claim-label','V'+String(c.version??'?').padStart(4,'0')+' · '+c.subject+' · '+(c.evidence||[]).join(' / ')),el('p','',c.text),el('small','',c.historical?'历史判断 · 不作为当前版本已验证结论':'Agent声明 · 来源可追溯，不代表科学结论已确认'));return row;};
      current.forEach(c=>panel.append(claimRow(c)));if(history.length){const old=el('details','raw');old.append(el('summary','',`历史版本判断（${history.length}条）`));history.forEach(c=>old.append(claimRow(c)));panel.append(old);}panel.append(el('h3','','未决问题'));
      const ul=el('ul','uncertainties');s.uncertainties.forEach(x=>ul.append(el('li','',x)));panel.append(ul);if(!s.uncertainties.length)panel.append(el('p','node-description','本节点没有另行登记未决问题。'));
    }return panel;
  }
  function maskInspector(data){
    const area=el('section','mask-inspector');area.append(el('h3','','分结构查看掩膜'),el('p','muted','选择S编号可单独检查。颜色只区分结构，不表示置信度；当前版本 '+data.version+'。'));
    const subjects=el('div','mask-subjects');subjects.append(button('全部结构',ui.maskSubject==='all'?'mask-chip active':'mask-chip',()=>{ui.maskSubject='all';render();}));
    data.structures.forEach(row=>{const b=button('',ui.maskSubject===row.id?'mask-chip active':'mask-chip',()=>{ui.maskSubject=row.id;render();});const dot=el('span','mask-color');dot.style.backgroundColor=`rgb(${row.color.join(',')})`;b.append(dot,document.createTextNode(row.id+' · '+row.pixels+' px'));subjects.append(b);});area.append(subjects);
    const options=el('div','mask-options');
    const scopes=el('div','segmented');[['local','共同局部'],['full','完整原图']].forEach(([key,title])=>scopes.append(button(title,ui.maskScope===key?'selected':'',()=>{ui.maskScope=key;render();})));
    const modes=el('div','segmented');[['outline','清晰轮廓'],['fill','半透明填充'],['raw','原图']].forEach(([key,title])=>modes.append(button(title,ui.maskMode===key?'selected':'',()=>{ui.maskMode=key;render();})));options.append(scopes,modes);area.append(options);
    const row=data.structures.find(r=>r.id===ui.maskSubject);if(!row&&ui.maskSubject!=='all')ui.maskSubject='all';
    const selected=(row?row.views:data.all)[ui.maskScope];const gallery=el('div','gallery mask-gallery');gallery.append(imageCard(selected[ui.maskMode]),imageCard(selected.support));area.append(gallery);
    area.append(el('p','note','左：当前选择的结构与原始像素。右：黑底白色为精确Mask支持域，便于检查边界。所有结构使用相同局部范围和亮度拉伸；放大采用最近邻。轮廓黑描边与连线仅辅助显示，不修改Mask。增强图为本次新增，未提供给历史模型。'));
    const grid=el('details','raw');grid.append(el('summary','','展开各结构独立像素图（'+data.structures.length+'个）'));
    const cards=el('div','gallery');data.structures.forEach(r=>cards.append(imageCard(r.views.local.support)));grid.append(cards);area.append(grid);return area;
  }
  function renderReference(target){
    const p=el('section','panel');p.append(el('h2','','人工局部参考对照'),el('p','node-description','人工参考只在全部预测封存后用于本地评价，模型未看到这些图。历史partial形态参考不等于完整专家弧像真值。'));
    const ev=ui.run.reference.evaluation,metrics=el('div','reference-stats');
    if(ev.stitch&&ev.system){
      p.append(el('p','note',ev.eligibility==='not_eligible'?'人工记录仍是草稿，不计入正式覆盖率。':'以下为已提交的部分正参考覆盖，不是准确率；未知与有效子集不算错误。'));
      [['拼接候选池覆盖',ev.stitch.candidate_pool_reference_groups_covered,ev.stitch.reference_count],['拼接最终保留覆盖',ev.stitch.final_reference_groups_covered,ev.stitch.reference_count],['系统候选池覆盖',ev.system.candidate_pool_reference_covered,ev.system.reference_count],['系统最终保留覆盖',ev.system.final_reference_covered,ev.system.reference_count]].forEach(([label,v,n])=>{const x=el('div');x.append(el('strong','',v==null?'未计分':`${v} / ${n}`),document.createTextNode(label));metrics.append(x);});
      p.append(el('p','note',`最终拼接状态：${decisionName[ev.stitch.final_selection_status]||ev.stitch.final_selection_status}；最终系统状态：${decisionName[ev.system.final_selection_status]||ev.system.final_selection_status}。暂缓或未完成时不冒充已给答案。`));
      const notation=groups=>groups.map(g=>'['+g.join(' + ')+']').join(' + ');
      if(ev.reference_system_members?.length){p.append(el('h3','','人工参考系统（封存后映射到当前S）'));ev.reference_system_members.forEach(g=>p.append(el('p','note',notation(g))));}
      if(ev.selected_system_members?.length){p.append(el('h3','','LLM最终保留系统'));ev.selected_system_members.forEach(row=>p.append(el('p','note',notation(row.groups))));}
    }else{[['旧Mask覆盖',ev.baseline?.reference_coverage],['最终Mask覆盖',ev.final?.reference_coverage]].forEach(([label,v])=>{const x=el('div');x.append(el('strong','',v==null?'—':number(v*100,1)+'%'),document.createTextNode(label));metrics.append(x);});const delta=el('div');delta.append(el('strong','',ev.changed_pixels==null?'—':number(ev.changed_pixels)),document.createTextNode('改变像素'));metrics.append(delta);}p.append(metrics);
    const gallery=el('div','gallery reference-gallery');ui.run.reference.images.forEach(im=>gallery.append(imageCard(im)));p.append(gallery);if(!ui.run.reference.images.length)p.append(el('p','empty-state',ev.stitch?'本例使用结构成员参考，覆盖统计见上方；没有另附人工像素叠加图。':'本次没有可用人工对照。'));
      if(ui.run.reference.controls?.length){p.append(el('h3','','已知几何的工具对照（非LLM结果）'),el('p','note','程序给定峰位置，检查工具是否误伤弧；分水岭候选在弧上亮结和干净弧中可移出大量真弧。橙色不代表污染。'));const controls=el('div','gallery');ui.run.reference.controls.forEach(im=>controls.append(imageCard(im)));p.append(controls);}
    const legend=el('p','note');legend.append(el('span','legend-red','红：程序Mask边界　'),el('span','legend-green','绿：历史partial参考　'),document.createTextNode('黄：重合边界。范围外像素未知，不按误检计；覆盖率不是分割准确率。'));p.append(legend);target.append(p);
  }
  let currentImage=null,scale=1;
  function zoom(value){if(!currentImage)return;scale=Math.min(8,Math.max(.1,value));const info=DATA.images[currentImage.image_id];$('full-image').style.width=Math.round(info.width*scale)+'px';$('zoom-label').textContent=Math.round(scale*100)+'%';}
  function fit(){if(!currentImage)return;const info=DATA.images[currentImage.image_id],v=$('image-viewport');zoom(Math.min((v.clientWidth-44)/info.width,(v.clientHeight-44)/info.height,1));}
    function openImage(ref){currentImage=ref;$('image-title').textContent=ref.label;$('image-caption').textContent=(ref.exposure_status==='unknown'?'请求附图，消费未确认 · ':ref.seen_by_model?'模型实际输入 · ':'程序产物／人工对照，模型未见 · ')+ref.caption;const image=$('full-image');image.src=DATA.images[ref.image_id].src;image.alt=ref.label;$('image-dialog').showModal();fit();}
  function version(){const box=$('version-content');box.replaceChildren();[['展示源码',RELEASE.fingerprint.slice(0,16)],['批准同步时间',date(RELEASE.approved_at)],['当前实跑协议',ui.run?.protocol||'暂无'],['页面生成时间',date(DATA.generated_at)]].forEach(([label,value])=>{const r=el('div','version-row');r.append(el('small','',label),el('p','',value));box.append(r);});
      const sources=Object.entries(ui.run?.runtime_sources||{}),changed=sources.filter(([p,h])=>p in (RELEASE.files||{})&&RELEASE.files[p]!==h).length;box.append(el('p','note',changed?`当前展示源码与这份实跑记录有${changed}个文件不同。页面更新没有重跑实验，请按实跑协议理解结果。`:'展示与实跑版本分别记录；更新页面不会自动重跑实验。'));const assets=sources.filter(([p])=>!(p in (RELEASE.files||{}))).length;if(assets)box.append(el('p','note',`${assets}个科学资产另由实跑协议冻结，不属于页面源码指纹。`));
    box.append(el('h3','','批准改动后的同步方式'),el('p','node-description','在B线根目录双击下面的命令，或由Codex在批准改动并完成验证后执行。它重新读取真实记录，更新这个HTML，不调用LLM。'),el('div','code','更新B线流程总览.cmd'),el('p','note','普通报告生成仅在源码与已批准展示指纹一致时自动刷新；发现未批准变化会保留旧页面并提示。更新后点击页面右上角“刷新”。'));$('version-dialog').showModal();
  }
  function closeDrawer(){$('node-drawer').hidden=true;$('investigation-canvas').restoreCamera?.();}
  function frameDrawer(){requestAnimationFrame(()=>{if(ui.view==='canvas'&&!$('node-drawer').hidden)$('investigation-canvas').frameBeside?.($('node-drawer').getBoundingClientRect());});}
  function openDrawer(id,tab,event){frameDrawer();ui.node=id;renderNodeNav();ui.event=event;if(tab)ui.tabs[id]=tab;$('node-drawer').hidden=false;$('drawer-content').replaceChildren(nodePanel(ui.run.stages.find(s=>s.id===id)));if(event)requestAnimationFrame(()=>{const target=[...$('drawer-content').getElementsByTagName('details')].find(d=>d.id==='event-'+event);target?.scrollIntoView({block:'nearest'});});}
  $('drawer-close').onclick=()=>{closeDrawer();};
  $('drawer-detail').onclick=()=>{ui.view='detail';ui.mode='node';ui.tabs[ui.node]='process';closeDrawer();render();const target=[...$('content').getElementsByTagName('details')].find(d=>d.id==='event-'+ui.event);(target||$('content')).scrollIntoView({block:'start'});};
  $('canvas-view').onclick=()=>{ui.view='canvas';render();};$('detail-view').onclick=()=>{ui.view='detail';closeDrawer();render();};
  $('compact').onclick=()=>{ui.mode='overview';render();};$('expand').onclick=()=>{ui.mode='all';render();};$('reference-button').onclick=()=>{ui.view='detail';closeDrawer();ui.mode='reference';render();$('content').scrollIntoView({behavior:'smooth'});};
  function syncSidebar(){const open=document.body.classList.contains('sidebar-open'),pinned=ui.view==='detail'&&window.innerWidth>=761;$('menu').setAttribute('aria-expanded',String(open||pinned));$('sidebar').inert=!(open||pinned);$('sidebar-scrim').hidden=pinned||!open;}
  function closeSidebar(){document.body.classList.remove('sidebar-open');syncSidebar();}
  $('all-trees').onclick=()=>{closeDrawer();$('investigation-canvas').expandAll();};
  window.addEventListener('resize',()=>{syncSidebar();frameDrawer();});
  $('node-search').oninput=renderNodeNav;
  $('search').oninput=e=>{ui.search=e.target.value;renderSidebar();};$('menu').onclick=()=>{document.body.classList.toggle('sidebar-open');syncSidebar();};$('sidebar-scrim').onclick=closeSidebar;$('reload').onclick=()=>location.reload();
  $('enter-backend').onclick=()=>{ui.view='detail';ui.mode='node';closeDrawer();closeSidebar();render();};
  $('return-canvas').onclick=()=>{ui.view='canvas';closeDrawer();closeSidebar();render();};
  window.addEventListener('hashchange',()=>{const next=location.hash==='#backend'?'detail':'canvas';if(ui.view!==next){ui.view=next;closeDrawer();closeSidebar();render();}});
  document.addEventListener('keydown',event=>{if(event.key==='Escape'&&!$('image-dialog').open&&!$('version-dialog').open){if(document.body.classList.contains('sidebar-open')){closeSidebar();$('menu').focus();}else if(!$('node-drawer').hidden){closeDrawer();}}});
  $('version-button').onclick=version;$('version-short').onclick=version;$('version-close').onclick=()=>$('version-dialog').close();$('image-close').onclick=()=>$('image-dialog').close();
  $('zoom-in').onclick=()=>zoom(scale*1.3);$('zoom-out').onclick=()=>zoom(scale/1.3);$('zoom-fit').onclick=fit;$('zoom-native').onclick=()=>zoom(1);
  for(const id of ['image-dialog','version-dialog'])$(id).addEventListener('click',e=>{if(e.target===$(id))$(id).close();});
  render();
})();
