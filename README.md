# 传统 SEP 可运行版
来源：v0.30.0-delivery，保留传统前景、SEP检测和规则流程。可选WCS改为延迟加载；缺少WCS时保留原生像素坐标，角度信息未知。

## 安装（Python 3.12）
在下载的仓库目录中创建独立环境并安装依赖：
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install "astropy>=7,<8" .
```
Linux/macOS 将 `.venv\Scripts\python` 换成 `.venv/bin/python`。
样本由使用者提供，不需要原作者的样本库、盘符、旧输出或密钥。

## 运行自己的样本
```powershell
.venv\Scripts\python run_traditional.py analyze "D:\data\my_sample.fits" --output "D:\results\my_sample"
```
支持标准FITS及Euclid VIS_FLUX/VIS_RMS。可用 `--center-x` 和 `--center-y` 指定目标。结果输出到指定目录；不需要LLM密钥。