import json
import pytest
def test_transient_replace_lock_retries_without_losing_previous(tmp_path,monkeypatch):
    from expert_agent.core import llm_client as m
    p=tmp_path/'state.json';p.write_text('{"old":1}')
    real=m.os.replace;attempts=[]
    def replace(a,b):
        attempts.append(1)
        if len(attempts)<3:raise PermissionError('sharing conflict')
        return real(a,b)
    monkeypatch.setattr(m.os,'replace',replace)
    m.atomic_json(p,{'new':2})
    assert json.loads(p.read_text())=={'new':2} and len(attempts)==3

def test_permanent_replace_error_is_bounded_and_preserves_old_file(tmp_path,monkeypatch):
    from expert_agent.core import llm_client as m
    p=tmp_path/'state.json';p.write_text('{"old":1}');attempts=[]
    def replace(*args):attempts.append(1);raise PermissionError('permanent')
    monkeypatch.setattr(m.os,'replace',replace);monkeypatch.setattr(m.time,'sleep',lambda _:None)
    with pytest.raises(PermissionError):m.atomic_json(p,{'new':2})
    assert len(attempts)==8 and json.loads(p.read_text())=={'old':1}
