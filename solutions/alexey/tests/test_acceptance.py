import numpy as np
from fastapi.testclient import TestClient
import pytest
from deployment.check_submission import check, ready, NOW
from src.common import MIN
from src.service.unified import create_app
from src.turn_now import inputs
from deployment.shadow import ledger

pytestmark = pytest.mark.weights


def test_full_receiver(tmp_path):
    check(tmp_path)


def test_latest_features_no_rd_or_future():
    rng = np.random.default_rng(42)
    a = np.asarray(ready()["items"][0]["features"] * 2)
    a[:, 0] = rng.normal(size=len(a))
    base = inputs(a)
    for i in [63, 70, 111, 127]:
        x = a[i - 63 : i + 1].copy()
        x[:, 0] = 100.0
        np.testing.assert_array_equal(inputs(x)[0], base[i - 63])
    a[100:, 1:5] *= 2
    np.testing.assert_array_equal(inputs(a)[:37], base[:37])


def test_pair_independent_of_rd(tmp_path):
    c = TestClient(
        create_app(
            db=tmp_path / "db", backup=True, current_turn=True, clock=lambda: NOW
        )
    )
    a, b = ready(symbol="A"), ready(symbol="B")
    for row in b["items"][0]["features"]:
        row[0] = -1.0e4
    res = [c.post("/v1/windows", json=k).json()["items"][0] for k in (a, b)]
    for key in ("state_probabilities", "event_probabilities"):
        assert res[0][key] == res[1][key]
        assert sum(res[0][key].values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad",
    [
        {"receivedAt": NOW + 1},
        {"computedAt": NOW + 1},
        {"availableAt": 10},
        {"observationMode": "estimated"},
    ],
)
def test_bad_provenance(tmp_path, bad):
    x = ready()
    x["items"][0]["rdProvenance"][-1].update(bad)
    c = TestClient(
        create_app(
            db=tmp_path / "db", backup=True, current_turn=True, clock=lambda: NOW
        )
    )
    assert c.post("/v1/windows", json=x).json()["items"][0]["status"] == "SKIPPED"
    assert not c.app.state.engine.queue.receiver.rows()


def test_missing_release(tmp_path):
    c = TestClient(
        create_app(
            db=tmp_path / "db",
            directory=tmp_path,
            backup=True,
            current_turn=True,
            clock=lambda: NOW,
        )
    )
    assert c.get("/v1/ready").status_code == 503
    assert c.post("/v1/windows", json=ready()).status_code == 503


def test_paper_positions():
    bars = {
        ("S", j * MIN): [100 + j, 100 + j, 100 + j, 100 + j, 1, (j + 1) * MIN]
        for j in range(15)
    }
    row = ("S", 0, MIN, MIN + 100, 1, -1)
    assert ledger([row], bars, "confirmed")[0]["closed"] == 0
    assert ledger([row], bars, "direction")[0]["closed"] == 1
    assert ledger([("S", 0, MIN, 2 * MIN, 1, 1)], bars, "direction")[0]["closed"] == 0


@pytest.mark.parametrize("change,expected", [
    ({}, "OK"),
    ({"featureWindowReadyAt": NOW + 1}, "SKIPPED"),
    ({"featureWindowReadyAt": 1}, "SKIPPED"),
    ({"featureSource": " "}, "SKIPPED"),
    ({"unverifiedExtra": True}, "SKIPPED"),
])
def test_feature_window_metadata(tmp_path, change, expected):
    packet = ready()
    points = packet["items"][0]["rdProvenance"]
    for point in points:
        point.update(featureSource="forward_candidate_monitor",
                     featureWindowReadyAt=point["availableAt"])
    points[-1].update(change)
    with TestClient(create_app(db=tmp_path / "db", backup=True, current_turn=True,
                               clock=lambda: NOW)) as client:
        item = client.post("/v1/windows", json=packet).json()["items"][0]
        assert item["status"] == expected
        if expected == "SKIPPED":
            assert not client.app.state.engine.queue.receiver.rows()
