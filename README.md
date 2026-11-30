# LensAgent B线：完整流程与人工校正

这是 **2026年11月29日晚至11月30日凌晨人工UI接入验收版**（验收记录最后更新02:44），更新于原B线发布分支。

流程：FITS → 11月14日自动择优传统前景拟合 → 旧识别网络与50%边界策略 → 结构调查 → 拼接 → 系统组合 → 原有ExpertWorkflow评级与结果HTML。争议复核关闭。保留人工前景、结构像素、拼接与组合校正入口；不包含之后202/208等正确率试验规则。评级尚未完成科学校准。

## 安装与启动

下载**本分支完整ZIP并解压**，安装Python 3.12（64位）。Windows双击 `安装B线.cmd`，完成后双击 `启动B线.cmd`。首次安装需联网下载Python依赖；无需作者目录、旧样本库或共享环境。

也可在仓库目录手动执行：
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -c constraints-python312.txt .
$env:DEEPSEEK_API_KEY="你自己的DeepSeek密钥"
.venv\Scripts\python run_b_ui.py
```
Linux/macOS将 `.venv\Scripts\python` 替换为 `.venv/bin/python`，设置密钥使用 `export DEEPSEEK_API_KEY=...`。不需要安装Napari。支持Python 3.12；依赖版本见constraints文件。

入口：FITS导入 `http://127.0.0.1:8768`，人工校正 `http://127.0.0.1:8769`。主界面运行完成后点击结果/总览；总览中的人工校正打开相应样本。可直接访问人工入口选择已完成样本。关闭启动终端即停止服务。端口冲突时用 `python run_b_ui.py --port 8878 --human-port 8879`。

## 自己的FITS与人工校正

当前支持**原生300×300 Euclid VIS切图**：`VIS_FLUX`、`VIS_RMS`，PSF可选。不是任意尺寸或任意仪器的通用FITS入口。

1. 选择一个或多个FITS，设置整批预算，点击开始。读取文件、打开UI、保存草稿不会调用模型；开始运行/应用并重算会调用DeepSeek并消耗使用者额度。相关图像与测量会发送到配置的API。
2. 输出写入本仓库 `outputs/hybrid_line_b`；完成后更新根目录 `B线流程总览.html`。原FITS不修改，输入副本/缓存、账本和结果留本机，不会自动上传GitHub。
3. 从完成样本打开人工校正：调整前景中心/区域、结构掩膜；拼接与组合可选自动或人工指定。保存草稿与应用重算分开；重算产生新版本，保留原结果与人工指导来源。人工圈区域不是自动授予A级，仍走原评级入口。
4. 无可用结构的输入明确记录 `no_structure`，不会伪造可编辑结果。人工编辑入口需要完整的已保存运行；外部路径或只有一张HTML的历史报告不能直接编辑。

命令行只做前景和识别准备（不调用模型）：
```powershell
.venv\Scripts\python run_b.py --input "D:\data\sample.fits" --output "outputs\hybrid_line_b\my_sample"
```
完整调用加 `--live --budget-rmb 20`；输出目录须为空。GUI整批及单次人工重算使用各自明确的预算账本；预算为按Token估算的程序限制，API实际扣费以服务商账单为准。密钥只用自己的环境变量，不放进Git或发送给作者。

## 发布与验证范围

科学源码/模型来源与发布适配记录在 `RELEASE_SOURCE.json`。跨机适配仅涉及自有密钥、本地路径、启动与展示；原始B工作区的隔离约束未改。代码、UI模板和所需旧数值模型随包提供，不包含研究样本、专家标签、运行结果、密钥、预算或神经建模权重。

CI在Windows/Linux检查离线单元测试、前端逻辑、合成FITS准备与界面HTTP服务。合成测试不发送真实模型请求，不代表科学正确率或完整付费链的跨机复现；更新的依赖补丁版本也不承诺与作者旧环境逐像素一致。API服务可用性和科学质量需使用者用自己的数据核验。
