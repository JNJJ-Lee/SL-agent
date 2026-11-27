import pytest
def test_prepare_cannot_write_outside_lane(tmp_path):
    from experiments.hybrid_line_b.arc_deblend.prepare import prepare
    with pytest.raises(ValueError,match='inside B'):
        prepare(tmp_path,aliases=[],output=tmp_path.parent/'outside_trial')
