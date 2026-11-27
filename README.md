# LensAgent B 线混合 Agent 代码版

2026-11-27 B 工作树代码快照。与传统 SEP 基线在独立分支发布；不覆盖原项目主分支。

主要流程：核验原图和传统前景缓存 → 旧识别模型结构 → DeepSeek 视觉调查与工具生成候选 → 可撤销区域分区 → 像的碎片拼接 → 多像系统假设 → 争议复核。允许多个工作假设或有理由暂缓，不自动发布正式 ABC。

入口代码：`experiments/hybrid_line_b/attachment_active/`；像素工具在 `peak_shape/`、`arc_attachments/`，前后端展示在 `dashboard.py`、`dashboard_ui/`。保留 HTML/CSS/JS **模板源码**，没有包含带样本的生成网页。

本快照的拼接选择上限24为运行后离线修复；不能将旧实验8项上限的失败改称已实跑成功。区域可操作和流程收尾都不代表科学准确率已经提高。

## B 线重跑所需的外部资产

本仓库不附带数据与历史运行目录。准备/实跑脚本需要用户自己提供原始 Euclid FITS、可验证的传统前景与旧识别缓存、观测 inventory，以及已训练的拼接/系统提议模型。历史入口按 `outputs/grouping_learning_20261102/run01/models.json`、`outputs/system_proposal_learning_20261102/run01/{model_all_final.json,runtime_numeric_binding.json}` 绑定这些外部模型；未提供时应停止，不伪造替代结果。

本机隔离入口 `RUN_LANE.cmd` / `ISOLATION.json` 不随代码上传，因其指向本机公共环境和私有数据。复现者需要在自己的独立环境配置数据路径及 `ISOLATION.json` 的 source_root、lane 等字段，并审查脚本中的历史固定日期/案例名单/输出路径。不要把 `--live` 当作首次安装验证命令。默认不应调用付费模型；密钥由复现者自己配置，不能提交 Git。

## 安装与查看

需要 Python 3.11+。在自己的独立虚拟环境中：

```sh
python -m venv .venv
# 激活虚拟环境后
python -m pip install -e ".[dev]"
python -m expert_agent.cli --help
```

依赖和命令入口见 `pyproject.toml`。没有安装依赖、提供输入并做环境验证之前，不承诺在另一台机器可直接科学复现。传统版本源自历史依赖范围，较新库的兼容性仍需核验；没有为了发布而修改历史科学算法。

## 这次没有上传什么

不含原始 FITS/RGB、Mask、样本库、实验输出、人工标注文件、付费请求回复、密钥、预算账本或带样本内容的 HTML。此分支是无父提交的代码快照，避免通过 Git 历史附带样本。下载代码不等于下载数据；本次也没有上传可供浏览的实验 HTML。

来源文件 SHA256 在 `RELEASE_SOURCE.json`。本机完整历史与科学运行记录继续独立保留。
