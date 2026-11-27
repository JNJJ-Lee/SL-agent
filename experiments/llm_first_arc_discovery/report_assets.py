"""Static report figures and project status update; no science inference."""
from expert_agent.portable_fonts import portable_font
from pathlib import Path
import shutil
import json
from PIL import Image,ImageDraw,ImageFont
from experiments.llm_first_arc_discovery.run import ROOT,OUT,read
from experiments.llm_first_arc_discovery.core import write_json


def architecture():
    im=Image.new('RGB',(1500,1000),'#0f172a'); d=ImageDraw.Draw(im)
    font=lambda size:portable_font('C:/Windows/Fonts/msyh.ttc',size)
    d.text((50,28),'LLM-First Arc Discovery',font=font(38),fill='#f8fafc')
    d.text((50,88),'独立原始图像路线 · 2026-11-26 · 工程过程已发生，科学精度未通过',font=font(24),fill='#cbd5e1')
    def card(x,y,w,h,title,lines,color='#38bdf8'):
        d.rounded_rectangle((x,y,x+w,y+h),radius=18,fill='#1e293b',outline=color,width=3)
        d.text((x+20,y+16),title,font=font(26),fill=color)
        for i,line in enumerate(lines):d.text((x+20,y+60+i*32),line,font=font(21),fill='#e2e8f0')
    def arrow(a,b,color='#94a3b8'):
        d.line([a,b],fill=color,width=4)
        x,y=b; dx,dy=b[0]-a[0],b[1]-a[1]
        if abs(dx)>abs(dy):d.polygon([(x,y),(x-12 if dx>0 else x+12,y-7),(x-12 if dx>0 else x+12,y+7)],fill=color)
        else:d.polygon([(x,y),(x-7,y-12 if dy>0 else y+12),(x+7,y-12 if dy>0 else y+12)],fill=color)
    card(50,165,420,170,'① 原始观测',['FITS → VIS_FLUX / VIS_RMS','300×300原始像素与散列','不读取旧网络、候选或残差'])
    card(540,165,420,170,'② 多视图与坐标',['全图 / 局部 / 线性 / asinh','固定网格辅助粗定位','精确数值定位核验失败'],'#fbbf24')
    card(1030,165,420,170,'③ DeepSeek自主提案',['形态、位置、竞争解释','允许无候选与保留不确定','9次提案，模型自行选择'])
    arrow((470,250),(540,250)); arrow((960,250),(1030,250)); arrow((1240,335),(1240,410))
    card(1030,410,420,180,'④ 程序生成与修改Mask',['几何栅格化 / 原始像素工具','8次实际重圈，2次显式测量','17版NPY / FITS / 叠加图'])
    card(540,410,420,180,'⑤ 返回真实图像与测量',['模型可修订 / 撤销 / 停止','每例8响应、16工具操作','末版送达 ≠ 判断科学正确'])
    arrow((1030,500),(960,500)); arrow((750,410),(750,335))
    card(50,410,420,180,'⑥ 全部运行封存',['4例首跑 + 2例重复','281份原始产物保留','人工参考没有送给模型'])
    arrow((540,500),(470,500)); arrow((260,590),(260,680))
    card(50,680,665,200,'⑦ 本地人工形态对照',['四例确认绘制与FITS网格一致','未画处未知；ABC不是像素真值','C006修订后移离参考；C104大圈混入前景','C048 / C250未覆盖已有人工结构'],'#fb7185')
    card(785,680,665,200,'当前决定：不扩大、不接正式流程',['保守账本占用约1.238元 / 20元','下一步：局部不饱和显示与分层定位核验','旧前景、正式ABC、M1与M2原记录保持','19项修复版离线测试 ≠ 新版科学实跑'],'#fbbf24')
    arrow((715,780),(785,780))
    d.text((50,929),'禁止路径：人工参考 / 旧Mask / 旧候选 / 旧建模输出 → LLM发现输入',font=font(24),fill='#fda4af')
    im.save(OUT/'architecture.png')


def status():
    marker='## 当前接手状态｜2026-11-26 LLM-First Arc Discovery独立先导'
    block='''
最新用户明确开启独立LLM-First实验，继续DeepSeek，总预算20元；该指令优先于旧M2接口待实施状态。新代码仅在experiments/llm_first_arc_discovery，发现只读原始VIS_FLUX/VIS_RMS，无旧网络/候选/Mask/残差输入。正式前景、ABC、M1知识与M2-0原记录不改。

已完成四例C006/C048/C104/C250首跑、C006/C250各一次同条件重复。36次天文模型响应，加3次合成响应共39次；生成17版Mask，9次提案、8次重圈。精确数值定位两次失败，固定网格粗定位烟雾测试通过。四份历史人工绘制与原始FITS网格逐像素核验通过，全部预测封存后才进行本地对照；参考是partial可见形态，不是完整专家弧像真值。

科学验收未通过：C006首跑人工覆盖24.6%，重复修订后0；C048/C250均0；C104覆盖100%但一个大圈混合多个结构和前景，不能称精准发现。C006迭代出现负收益，两例重复结果不稳定。完整流程参与有实证，强度/边缘精修工具收益未有实跑证据。

完成证据：REPORT_LINK。281份运行/核验文件封存、859份既有受保护文件不变；当前修复版19项离线测试通过，独立复查无新增P1/P2。原实跑源码另存，冻结协议未重写；修复版未再次付费实跑。保守调用估算1.1746863元，加失败预留账本占用1.237653元/20元。

当前所在：六模块的模块四“视觉观察与结构操作”独立实验支线。下一项唯一任务：先研究局部不饱和多拉伸与分层网格定位，在新合成场景验证坐标及修订回访，再决定冻结新的小批开发对照。当前不扩到335例、不接生产；旧M2接口研究保持历史状态，不自动推进M2-1。用户无需补画、提供阈值或追加预算，可先审阅红/绿对照图。不生成ZIP/合并TXT交接包。

'''
    for path,link in [(ROOT/'PROJECT_DIRECTION_CN.md','[独立先导报告](outputs/llm_first_arc_discovery_20261126/报告_CN.md)'),
                      (ROOT/'docs/20261123_science_roadmap/建设路线与执行状态_CN.md','[独立先导报告](../../outputs/llm_first_arc_discovery_20261126/报告_CN.md)')]:
        content=path.read_text(encoding='utf8')
        if marker in content: raise ValueError('status already updated')
        title,rest=content.split('\n',1)
        path.write_text(title+'\n\n'+marker+'\n'+block.replace('REPORT_LINK',link)+rest,encoding='utf8')
    source=ROOT/'docs/20261029_backend_architecture/流程图状态.json'; data=read(source)
    before=OUT/'before_global_map'; before.mkdir(exist_ok=False)
    shutil.copy2(source,before/source.name)
    for f in ['global-flow.png','global-flow.svg','index.html']:
        p=ROOT/'outputs/backend_architecture_map'/f
        if p.exists():shutil.copy2(p,before/f)
    data['prior_work_focus_20261125_before_llm_first']=data['work_focus']
    data['version']='v82 · 2026-11-26'; data['date']='2026-11-26'
    data['work_focus']={
        'primary_node':'observations','title':'LLM-First：原始图像自主发现独立先导',
        'explanation':'六模块中的模块四独立支线；不读旧候选、Mask或残差，不替换正式流程。过程参与有证据，定位和科学精度未通过。',
        'done':['四例首跑＋两次重复；36次天文响应、17版Mask','多图真实核验；精确定位失败，粗格选择有限通过','参考留本地；281产物封存，859既有文件不变','19项修复版离线测试通过，原失败保留'],
        'next':['先验证局部不饱和显示与分层网格定位','新合成场景检查区域修订是否可重复改善'],
        'remaining':['准确弧像发现、轮廓与结构分离未通过','像素工具净收益与稳定性未通过','不扩大335例，不接生产；M2-1未启动'],
        'sample_sufficiency':'当前无需补画；已有局部形态参考足以诊断失败，不是全图像素真值。'}
    data['delivery']['current_science_iteration']='outputs/llm_first_arc_discovery_20261126/报告_CN.md'
    data['delivery']['current_phase']='LLM-First独立先导完成；科学精度未通过，不扩大'
    data['current_phase']='independent raw-only LLM-first pilot executed; scientific localization/segmentation failed; no production replacement'
    data['llm_first_arc_discovery']={'report':'outputs/llm_first_arc_discovery_20261126/报告_CN.md','gallery':'outputs/llm_first_arc_discovery_20261126/index.html','architecture':'outputs/llm_first_arc_discovery_20261126/architecture.png','status':'pilot_complete_scientific_acceptance_failed','production_replaced':False}
    node=next(n for n in data['nodes'] if n['id']=='observations')
    node['evidence'].append('outputs/llm_first_arc_discovery_20261126/报告_CN.md')
    node['independent_llm_first']='4例6会话原始图自主提案与Mask回路已实跑；发现与精度未通过，旧主流程保留。'
    write_json(source,data)


if __name__=='__main__':
    architecture(); status(); print('report architecture and roadmap status updated')
