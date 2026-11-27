# LLM视觉工作流 v1

这是独立实验入口，生产流程、旧视觉、M1权重、拼接组合及ABC不变。

## 使用

在项目根目录用项目`.venv/Scripts/python.exe`运行：

```powershell
.\.venv\Scripts\python.exe scripts/run_llm_visual_workflow_20261121.py prepare
.\.venv\Scripts\python.exe scripts/run_llm_visual_workflow_20261121.py demo
.\.venv\Scripts\python.exe scripts/run_llm_visual_workflow_20261121.py live --cases F17
.\.venv\Scripts\python.exe scripts/run_llm_visual_workflow_20261121.py live
.\.venv\Scripts\python.exe scripts/run_llm_visual_workflow_20261121.py report
```

`live`仅在明确允许这批图像外发及费用后执行。用户已明确授权原8例及C119，并取消用户费用上限；首次与新增对象的审批拒绝均在明确授权后才执行，没有绕过。原8例已运行，C119可用`measurement`模式复用已完成结果。`demo`是程序编写的本地fixture，不能当LLM分析成绩。

## 入口和复用

|原接口|新接线|
|---|---|
|`core/llm_client.py`：密钥、BudgetLedger、atomic_json、endpoint|`client.py`：独立VisionConfig、PNG data URL、原生Function Tools；旧文本配置不覆盖|
|`vision/structure_pixels.py:crop_slices`|`evidence.py:crop_evidence`：先严格验证边界，再复用切片，整图和裁剪共用像素与显示拉伸|
|已有cohort_v1 `vision_artifacts.npz`|只读allowlist加载data/rms/model/residual/psf及旧结构响应/有效域，无人工掩膜|
|冻结v02/A `UNet`和`pilot.normalize_input`|观测VIS/RMS单独推理8例，写新目录；不读教师，不重训|
|`numeric_scene_measurements.aperture_probe`|`aperture_contrast`工具；名义噪声，不认证真实源通量/透镜身份|
|`local_observation_measurements.directional_profile`|`local_profile`工具；指定方向局部剖面，不认证源固有宽度|
|`ordinary_case_graph._proposals`的members/source_partitions|`candidates.py`复用成员和分区校验，仅增加粗框几何及快照元数据|

## 图像和坐标

原观测300×300、native像素xy/0起点、左下原点、x向右y向上；PNG原尺寸300×300，`PNG列=x、行=299-y`。M1图150×150按已验收的固定中心映射放入`[75:225,75:225]`，外部透明未知；全预测方形是推理域，不借用教师拟合圆或教师mask。旧结构图仅沿用自身缓存有效域。

VIS按输入RMS中位数asinh/4，M1沿用同类编码，显示范围固定[-0.5,2]；RMS是整图log10比例的1/99百分位显示。裁剪不重新拉伸，不插值，不修改原图。图像元数据含ID、类型、尺寸、方向、显示方式、来源hash及版本；外发删除本地绝对路径。未知域不作为负证据。

旧结构响应未标定，缓存缺准确checkpoint版本就明确未知。新增M1推理绑定实际checkpoint和观测cache hash，7例曾在outer train，C060不在训练清单；这些是开发演示，不作新天体独立成绩。C048/C026/C259与既有v02/A预测逐位一致。

## 工作流和预算

首次只发送VIS/RMS，不泄露辅助图、人工参考或教师。随后发送旧结构/M1双图，模型可请求工具，最后根据结果修订；无需工具可提前结束。最多3次分析响应，最多6次裁剪/测量。只有三个只读Function Tools：`crop_evidence`、`aperture_contrast`、`local_profile`，所有参数由程序检查，必须给purpose/discriminator/change_condition。

候选可create/modify/split/merge/exclude/compare/restore。修改写新快照、保留旧观测；exclude可指定hypothesis_id保留竞争假设，省略则明确记为全局排除。几何为粗bbox，不是精确mask或物理像真值。时间顺序版本+previous_version_id+hash+transaction_id绑定每次变动。运行本身有OS互斥锁。

独立配置在`outputs/llm_vision_workflow_20261121/settings/vision_settings.json`，model=deepseek-flash。当前执行拨款2.5元来自原剩余3.6923279元，实跑前在原ledger保留同额，防止文本/视觉双花；完成后结算。用户后来取消了费用上限，授权见authorization_update.json；2.5元只是尚未耗尽的执行拨款，后续必要任务可依授权调整，不需要再次申请同一费用权限。原文本设置文件不改。费用按官方峰价和保守换算估计，不是精确账单；超时保留预算，不自动重试。

## 中断恢复

同一live命令会复用完成对象；分析JSON、API待确认状态、完整消息、工具事务、不可变候选快照均保存。API响应先落盘，之后工具/候选按事务复用。明确的发送前配置错误可修复后重试；网络结果未确认时停住，不自动重复付费。输入hash、元数据、Prompt或预算合同变化需新版本目录，不允许偷偷把旧分析贴到新图。

## 当前验收边界

74项新增测试通过，9例24次真实图像调用完成，估算0.6334元。C060实际主动裁剪VIS/RMS，收到新图并保存修订；9例没有实际数值测量及显式拆并/排除。23个候选版本，3例成员集合变化。首批v1.0保留原始结果，后续默认v1.1明确Lens前景与Source语义，旧分析按自己的版本恢复。C060原工具回合自然语言理由被旧解析器误记JSON错误，现已修复并保留旧日志。人工参考另存本地，8例含部分参考和draft，C060有后续撤回意见。粗框与原子/系统缺认证映射时，不用臆造IoU阈值填科学成绩；严格科学错误计数不可判。完整实际报告位于outputs/llm_vision_workflow_20261121/实际运行验收报告_CN.md。并列辅助图不是独立物理观测，System Prompt也不能代替识别能力验证。

官方接口核对：
- https://api-docs.deepseek.com/guides/vision/
- https://api-docs.deepseek.com/guides/tool_calls/
- https://api-docs.deepseek.com/quick_start/pricing/
