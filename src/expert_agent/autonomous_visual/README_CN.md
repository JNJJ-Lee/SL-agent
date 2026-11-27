# LensAgent V2 精确原子实验入口

11月23日区域证据与评级回访入口为 `scripts/run_regional_grade_20261123.py`，同四例冻结输入复跑、真实补测和本地对照见[实施与同例对照](../../../docs/20261123_regional_grade/实施与同例对照_CN.md)。run04新增两条错判，run05全部未决。当前v3增加明确终判外层的无损兼容，尚无评级净收益。

V2 接收绑定观测、精确原子注册与实际模型图。`AtomEngine` 以原始 mask 并集生成候选像，构造内部原子不重叠的系统，并可为相同范围提供拆分对照。`ScienceTools` 提供孔径、剖面、几何、路径、前景依赖和规则检索。`Agent` 按问题调用并保存原生工具和图像证据，验证解释引用，登记未决，并记录可恢复的回复。

[最新真实运行及验收记录](../../../docs/20261122_scientific_iteration/迭代与验收_CN.md)记录 11 月 22 日当前阶段。C008、C104、C048 的 V3 和 C250 的 V4 完成真实调查及解释。视觉试判仅一个出级且与专家不符。此分支仍用于实验，各版本运行分别留存。

## 运行顺序

在工作区运行，输出路径使用新目录。`prepare` 只准备观测。`live` 使用已授权的观测和证据范围向 DeepSeek 发送请求。评估程序单独在本地读取答案。

```powershell
.\.venv\Scripts\python.exe scripts/run_autonomous_visual_20261122.py prepare --cases C008 --out outputs/autonomous_visual_dev/prepare
.\.venv\Scripts\python.exe scripts/run_autonomous_visual_20261122.py live --cases C008 --out outputs/autonomous_visual_dev/live
.\.venv\Scripts\python.exe scripts/verify_autonomous_visual_20261122.py --run outputs/autonomous_visual_dev/live
.\.venv\Scripts\python.exe scripts/run_autonomous_q1_grade_trial_20261122.py --run outputs/autonomous_visual_dev/live --out outputs/autonomous_visual_dev/grade --cases C008
```

评级试判的 `trial_rows.json` 按 335 例框架用 `scripts/evaluate_autonomous_visual_20261122.py freeze` 封存，再用 `evaluate` 本地读取发布表。评估对象按完整本地 ID 对齐。云端推理和评级入口无答案参数。

V2 只读原始观测和已生成的辅助结果。精确像素新分割、可靠共 PSF 颜色、普通解释的前向预测模型以及正式评级校准均待完成。
