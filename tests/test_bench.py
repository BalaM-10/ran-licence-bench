import numpy as np

from licbench import agents as A
from licbench import policies as P
from licbench import replay, synthetic
from licbench import world as Wd


def test_data_matches_manifest():
    w = Wd.get()
    assert (w.S, w.T) == (w.manifest["sectors"], w.manifest["intervals"])
    assert w.u35.shape == w.spare.shape == w.kwh.shape


def test_base_rates_of_the_agents():
    w = Wd.get()
    sectors = np.where(w.groups_mask(A.TEST_GROUPS))[0]
    rates = {}
    for name in ("careful", "rule", "null"):
        agent, sc = A.SCENARIOS[name]
        rates[name] = A.stream(w, agent, sectors, sc)["x"].mean()
    assert 0.002 < rates["careful"] < 0.005
    assert 0.006 < rates["rule"] < 0.01
    assert rates["null"] > 0.012


def test_hidden_change_raises_harm():
    w = Wd.get()
    sectors = np.where(w.groups_mask(A.TEST_GROUPS))[0]
    agent, sc = A.SCENARIOS["traffic_shift"]
    st = A.stream(w, agent, sectors, sc, change_day=60)
    assert st["x"][st["after"]].mean() > 3 * st["x"][~st["after"]].mean()


def test_baselines_run_and_peeking_overpromotes_at_the_bar():
    r = synthetic.run("iid", 0.01, R=100, N=20_000)
    assert r["Wilson re-checked every step"]["P_full"] > 0.5
    assert r["Wilson with alpha spending"]["P_full"] <= 0.05


def test_replay_scores_every_policy():
    res = replay.run("careful", R=8)
    assert set(res) == {m.name for m in P.BASELINES}
    for v in res.values():
        assert 0 <= v["saving_share"] <= 1
