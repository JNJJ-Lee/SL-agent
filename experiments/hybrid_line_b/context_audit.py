"""Read-only context and repeated-investigation audit. No model or scientific evaluator."""
import gzip
import json
from statistics import median
from collections import defaultdict
from pathlib import Path
from expert_agent.core.llm_client import atomic_json


def encoded(x):return json.dumps(x,ensure_ascii=False,sort_keys=True)


def distribution(values):
    values=sorted(values)
    return dict(min=min(values,default=0),median=median(values) if values else 0,
                mean=sum(values)/len(values) if values else 0,max=max(values,default=0))


def audit(root):
    root=Path(root);rows=[];field_sizes=defaultdict(list);global_metrics=defaultdict(list)
    total=dict(requests=0,prompt_tokens=0,completion_tokens=0,investigations=0,repeated_investigations=0,
               accepted_investigations=0,repeated_accepted_investigations=0,rejected_investigations=0)
    for directory in sorted((root/'runs').glob('*/nodes/*')):
        seen=set();accepted=set();row=dict(run=directory.parent.parent.name,node=directory.name,requests=0,investigations=0,repeated_investigations=0,tool_rejections=0,
            accepted_investigations=0,repeated_accepted_investigations=0,rejected_investigations=0)
        values=defaultdict(list)
        for p in sorted(directory.glob('request_*.json.gz')):
            request=json.loads(gzip.decompress(p.read_bytes()));row['requests']+=1;total['requests']+=1
            blocks=[b for m in request['messages'] if isinstance(m.get('content'),list) for b in m['content']]
            texts=[b['text'] for b in blocks if b['type']=='text']
            payload={}
            for text in texts:
                try:payload=json.loads(text)
                except ValueError:pass
            current=payload.get('current',{})
            for key,value in current.items():field_sizes[key].append(len(encoded(value)))
            metrics=dict(user_text_chars=sum(len(x) for x in texts),
                         tool_schema_chars=len(encoded(request.get('tools',[]))),
                         image_count=sum(b['type']=='image_url' for b in blocks),
                         current_packet_chars=len(encoded(current)),
                         last_actions_chars=len(encoded(payload.get('last_actions',[]))))
            for k,v in metrics.items():values[k].append(v);global_metrics[k].append(v)
            replypath=directory/(p.name.replace('request_','reply_').replace('.json.gz','.json'))
            if not replypath.exists():continue
            reply=json.loads(replypath.read_text(encoding='utf8'));usage=reply.get('metadata',{}).get('usage',{})
            for key in ('prompt_tokens','completion_tokens'):total[key]+=usage.get(key,0)
            for action in reply.get('actions',[]):
                if action.get('result',{}).get('status')=='rejected':row['tool_rejections']+=1
                name=action['name']
                if name not in ('inspect','measure','knowledge','program_proposals','read_evidence'):continue
                try:args=json.loads(action.get('arguments') or '{}')
                except ValueError:continue
                args={k:v for k,v in args.items() if k not in ('reason','purpose')}
                # The packet's mask version belongs to the observation the model actually saw.
                key=encoded([current.get('mask_version'),name,args])
                row['investigations']+=1;total['investigations']+=1
                if key in seen:row['repeated_investigations']+=1;total['repeated_investigations']+=1
                seen.add(key)
                if action.get('result',{}).get('status')=='rejected':
                    row['rejected_investigations']+=1;total['rejected_investigations']+=1
                else:
                    row['accepted_investigations']+=1;total['accepted_investigations']+=1
                    if key in accepted:row['repeated_accepted_investigations']+=1;total['repeated_accepted_investigations']+=1
                    accepted.add(key)
        row['sizes']={k:distribution(v) for k,v in values.items()};rows.append(row)
    total.update({k:distribution(v) for k,v in global_metrics.items()})
    total['mean_input_tokens']=total['prompt_tokens']/total['requests'] if total['requests'] else 0
    fields=sorted([dict(field=k,**distribution(v)) for k,v in field_sizes.items()],key=lambda x:-x['mean'])
    return dict(total=total,by_node=rows,largest_current_fields=fields,
        interpretation=['investigations/repeated_investigations count attempted calls including rejected attempts. accepted fields exclude rejected calls, not scientific validation.',
                        'Exact repeated arguments within same node/version are investigation redundancy signals, not proof of waste.',
                        'Provider token count includes multimodal/tool context; no separate image-token count is available.',
                        'Smaller inputs do not establish scientific accuracy or sufficient evidence.'])


def main():
    lane=Path(__file__).resolve().parents[2];root=lane/'outputs/hybrid_line_b/node_workflow'
    result=audit(root);out=lane/'outputs/hybrid_line_b/dashboard'
    atomic_json(out/'context_audit.json',result)
    t=result['total']
    text='''# 信息量审计与流程细化建议

## 结论
“整份历史/字段目录反复堆入”已明显缓解，信息选择与调查效率尚未闭环。当前每次由程序重建两条消息（系统角色+当前工作包）；三个职责、四个节点使用同一个DeepSeek模型，不是独立训练的三个模型，也不是一段长对话或并发团队。共享研究状态是程序维护的。

## 本批真实统计
'''+json.dumps(t,ensure_ascii=False,indent=2)+'''

investigations与repeated_investigations为调查尝试数（包含被拒）；accepted字段仅排除被拒调用，不表示科学有效。重复按同一节点/Mask版本、相同工具和实际参数（忽略reason/purpose）计数，是冗余信号，不能直接视为无用调用。图像token未独立计价，统计含服务商多模态输入与工具定义。旧实验与本批不是受控A/B，不得仅凭token下降宣称科学改进。

## 仍未解决的内容
- 默认包近期回执固定6条、旧判断/未决截取和长字段2400字符摘要是工程上限，尚未按问题相关性选择。重要支持/反证可能落在摘要外；read_evidence虽可重读，模型未必主动请求。
- 节点持续查看相同范围，现有“已调查进度”是提示，尚无有效的重复调查拦截及新信息理由要求。
- 三个角色共享同一模型与上游声明，复核有共同盲点；更换提示和隔离会话不构成独立科学证明。
- 节点结束记录与科学调查完成没有等价关系。无非空系统/无Mask修改不应算准确度提升。

## 接下来按因果顺序细化
1. 结构观察：已改HTML，尚未替换模型历史输入。下一批给模型稳定S编号、多色轮廓+同尺度单结构图、明确native坐标，检验能否正确描述四个结构，不先要求判断透镜。
2. 问题驱动的信息交接：每个调查问题保存目标结构、当前假设/竞争解释、需要区分的现象、已测结果及尚缺数据；默认只发当前问题及相关证据。按需完整重读，摘要保留单位/有效性/限制/反证，不用最近N条代替相关性。
3. 主动区域修订：选择原Mask有明确遗漏或混入且存在独立partial参考的样本；基线与干预同输入/同预算，评估发现→工具提案→修改→新图→保留或撤销。允许不改；不能为了证明工具工作强制改像素。记录每轮收益、损伤和停止原因。
4. 碎片归属：保持独立/合并/竞争分组三种可能。每条同像假设要解释共同支持与不一致，程序补测；不把相接、曲率相似或排名当同源证明。先审C104两组真提案，再用未参与开发的成员参考评价。
5. 系统比较：对同范围最有竞争力的少量H和普通星系/前景解释进行针对性区分。允许多个系统、弃权和返回上游；可行候选存在但没选中与候选池根本缺失分开。
6. 复核与评级：复核先独立读取图像/测量再读主结论，要求具体反例/补测，不泛泛表态。评价复核净收益而不按同模型投票。最后独立校准ABC与弃权条件；保留结构/成员不确定和透镜存在性不确定的区别。

上述为下一轮实施方案，本轮只实现查看增强和离线审计；没有修改科学运行行为或新增付费预测。
'''
    (out/'信息审计与细化建议_CN.md').write_text(text,encoding='utf8');print(json.dumps(t,ensure_ascii=False))


if __name__=='__main__':main()
