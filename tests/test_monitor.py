import src.monitor as m


def perf(chute):
    return {"auc_train": 0.8, "auc_lot": 0.8 - chute, "chute": chute}


def test_forte_derive_reentraine(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "REPORTS", tmp_path)
    assert m.decider(0.43, perf(0.0))["reentrainer"] is True


def test_pas_de_derive_rien_a_faire(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "REPORTS", tmp_path)
    assert m.decider(0.0, perf(0.01))["reentrainer"] is False


def test_baisse_auc_reentraine(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "REPORTS", tmp_path)
    assert m.decider(0.0, perf(0.08))["reentrainer"] is True
