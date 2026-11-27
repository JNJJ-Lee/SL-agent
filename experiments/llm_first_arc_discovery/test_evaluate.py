import numpy as np
from experiments.llm_first_arc_discovery.evaluate import manual_masks, overlap


def test_partial_reference_does_not_label_unknown_as_false_positive():
    pred=np.zeros((300,300),bool); pred[10:20,10:20]=True
    ref=np.zeros_like(pred); ref[10:15,10:15]=True
    r=overlap(pred,ref)
    assert r['reference_coverage']==1 and r['predicted_outside_reference_pixels']==75
    assert 'false_positive' not in r and r['iou_geometry']==.25


def test_manual_brush_erase_and_native_coordinates():
    r={'shape':[300,300],'objects':[{'operations':[
        {'tool':'brush','mode':'add','points':[[10,20],[14,20]],'radius':1},
        {'tool':'brush','mode':'erase','points':[[10,20]],'radius':.1}]}]}
    m=manual_masks(r)[0]
    assert m[20,14] and not m[20,10] and not m[14,20]
