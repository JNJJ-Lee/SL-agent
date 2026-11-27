"""Display-only mask descriptions, using saved native arrays without refitting."""
from __future__ import annotations
import numpy as np

# Semantic names, colours and visibility are intentionally independent. A SEP
# footprint is an observed segmentation, not a true galaxy-light boundary.
LAYERS = (
    ('target', '运行目标轮廓（绿色）', '#28c86f', True, '原始机器运行来自SEP；人工重拟合可为人工核心标签，均非完整前景光分布'),
    ('fit', '机器拟合排除', '#398cff', True, 'fit_mask=True：不参加初始拟合；与保护权重分别保留'),
    ('weight', '机器自动保护', '#ffb22c', True, '显示1−保护权重；权重0为完全排除，权重1为不降权'),
    ('analysis', '机器分析排除（边界）', '#e54cba', True, 'source_mask=True：不参加下游结构搜索；边界显示以便与蓝色拟合排除重叠比较'),
    ('foreground_extent', '人工前景可见范围', '#ffd166', True, '用于学习绿色目标范围；与保守核心分开，不送入当前拟合'),
    ('core', '人工可信核心', '#25c7bb', True, '用户保守核心；不是完整星系光分布'),
    ('protection', '人工源保护', '#65c7ff', True, '人工拟合排除，但仍允许结构分析'),
    ('ignore', '人工忽略区域', '#f875a7', True, '人工要求拟合与分析均排除'),
    ('evaluation_region', '局部评价范围', '#a991ff', False, '只限定评价适用范围，不修改拟合掩膜'),
)


def native_layers(arrays, machine, human):
    """Return display values; absent, empty and actually selected stay distinct."""
    segmentation = arrays.get('machine_segmentation')
    label = machine.get('center_selection', {}).get('selected_sep_label')
    target = None
    if segmentation is not None and isinstance(label, (int, np.integer)) and np.any(segmentation == label):
        target = np.asarray(segmentation == label, dtype=bool)
    weight = arrays.get('machine_source_protection_weight')
    protection_strength = None if weight is None else 1.0 - np.asarray(weight, dtype=float)
    values = dict(target=target, fit=arrays.get('machine_fit_mask'), weight=protection_strength,
        analysis=arrays.get('machine_source_mask'), **{k:human.get(k) for k in
            ('foreground_extent','core','protection','ignore','evaluation_region')})
    return values


def boundary(mask):
    from scipy.ndimage import binary_erosion
    mask = np.asarray(mask, bool)
    return mask & ~binary_erosion(mask, border_value=0)
