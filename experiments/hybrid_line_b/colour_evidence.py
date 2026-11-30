"""B-line colour availability contract.

This module never invents colour from a greyscale VIS image. It only audits
declared input bands; calibrated per-structure measurements are a later step.
"""

SCIENCE_BANDS={'VIS','Y','J','H','NIR_Y','NIR_J','NIR_H','G','R','I','Z'}


def audit_bundle(bundle):
    images=bundle.get('images',[]) if isinstance(bundle,dict) else []
    bands=sorted({str(row.get('image_type') or row.get('band')).upper()
                  for row in images if isinstance(row,dict)
                  and row.get('status','available')=='available'
                  and str(row.get('image_type') or row.get('band')).upper() in SCIENCE_BANDS})
    if len(bands)<2:
        return dict(status='unavailable',bands=bands,science_band_count=len(bands),
                    pair_status='not_measured',grade_effect='none',
                    reason='当前输入没有至少两个真实科学波段；VIS伪彩色不算颜色证据。')
    return dict(status='available',bands=bands,science_band_count=len(bands),
                pair_status='not_measured',grade_effect='pending_quality_control',
                reason='发现多个声明波段，但尚未完成配准、PSF统一、背景和逐结构颜色测量。')
