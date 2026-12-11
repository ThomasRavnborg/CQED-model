"""Result store: caching, keep-best merging and sharing between two stores
(standing in for the notebook and the GUI). Uses fake results, so it is fast."""
import pandas as pd

from cqed_cat.store import MODEL_VERSION, ResultStore, canonical, point_key
from cqed_cat.sweep import grid_points


def _result(F):
    return dict(F=F, alpha=1.0, r_out=0.0, dc=1.0, om_p=2.0, phi=0.5, on_bound="",
                method="test", nfev=1, runtime_s=0.0,
                timestamp=pd.Timestamp.now().isoformat(timespec="seconds"),
                model_version=MODEL_VERSION)


def test_key_is_canonical():
    # aliases, defaults and float noise do not change the key
    assert point_key(dict(rot_err=0.01)) == point_key(dict(rot_err1=0.01, rot_err2=0.01))
    assert point_key(dict(C=105)) == point_key({})
    assert point_key(dict(C=0.1 + 0.2)) == point_key(dict(C=0.3))
    assert point_key(dict(C=106)) != point_key({})
    assert canonical(dict(r_in=0.3))["fit_r"] is True


def test_put_get_and_keep_best(tmp_path):
    s = ResultStore(tmp_path / "r.csv")
    q = dict(C=50, eta=0.9)
    assert s.get(q) is None
    assert s.put(q, _result(0.8))
    assert not s.put(q, _result(0.7))          # worse: ignored
    assert s.put(q, _result(0.9))              # better: replaces
    assert s.get(q)["F"] == 0.9
    assert len(ResultStore(tmp_path / "r.csv")) == 1      # persisted


def test_two_stores_share_results(tmp_path):
    path = tmp_path / "r.csv"
    notebook, gui = ResultStore(path), ResultStore(path)
    notebook.put(dict(C=10), _result(0.5))
    gui.put(dict(C=20), _result(0.6))          # must not overwrite the notebook's row
    assert gui.get(dict(C=10))["F"] == 0.5
    assert notebook.get(dict(C=20))["F"] == 0.6
    assert len(ResultStore(path)) == 2
    assert notebook.drop(C=10) == 1
    assert gui.get(dict(C=10)) is None and len(ResultStore(path)) == 1


def test_grid_points():
    pts = grid_points({"eta": 0.9}, {"C": [1, 2], "ds": [3, 4]})
    assert [(p["C"], p["ds"]) for p in pts] == [(1, 3), (1, 4), (2, 4), (2, 3)]
    assert grid_points({"C": 5}, {}) == [{"C": 5}]
