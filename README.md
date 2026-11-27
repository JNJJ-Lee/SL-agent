# B线混合 Agent：自有样本入口
新入口从用户FITS重新执行传统前景处理和旧识别，生成本次区域记录，然后进入DeepSeek区域调查、拼接、系统组合和复核。运行所需的旧识别与数值提议模型已包含；无需历史inventory或旧实验缓存。禁止建模神经网络。ABC仍待科学校准。

## 安装（Python 3.12）
在下载的仓库目录中创建独立环境并安装依赖：
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install "astropy>=7,<8" .
```
Linux/macOS 将 `.venv\Scripts\python` 换成 `.venv/bin/python`。
样本由使用者提供，不需要原作者的样本库、盘符、旧输出或密钥。

## 完整运行自己的样本
B线当前支持原生300×300的Euclid VIS切图（VIS_FLUX，VIS_RMS，PSF可选）。在PowerShell设置自己的DeepSeek密钥后运行：
```powershell
$env:DEEPSEEK_API_KEY="你自己的密钥"
.venv\Scripts\python run_b.py --input "D:\data\my_sample.fits" --output "D:\results\my_sample" --live --budget-rmb 20
```
Linux/macOS使用 `export DEEPSEEK_API_KEY=...`。密钥不写入仓库；所有节点及回访共用输出目录下的预算账本。输出目录必须为空，已有结果不会覆盖。上限是程序按Token价格估算的预算。
如只检查新样本的前景、旧识别和输入准备，可去掉 `--live --budget-rmb 20`；这不是完整LLM运行，result.json会明确标prepared/model_called=false。无结构时标no_structure，不伪造透镜结果。
本版固定使用打包模型及Python3.12特征实现。区域可操作不等于识别准确，参考覆盖和流程收尾不能当成科学准确率。