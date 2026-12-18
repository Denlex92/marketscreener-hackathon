"""Real loopback HTTP roundtrip of the acceptance profile. Synthetic inputs only."""

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from src.common import MIN, write
from src.service.unified import create_app
from src.transport.outbox import mock_app
from deployment.smoke import serve
from deployment.check_adapter import NOW, packet


def ready(now=NOW, symbol="DEMO"):
    p = packet(now, symbol)
    p["generatedAt"] = datetime.fromtimestamp(now / 1000, timezone.utc).isoformat()
    item = p["items"][0]
    item["rdProvenance"] = [
        dict(
            rdVersion="rd-minute-close-v1",
            observationMode="observed",
            availableAt=item["windowStartTimestamp"] + (j + 1) * MIN,
            receivedAt=item["windowStartTimestamp"] + (j + 1) * MIN,
            computedAt=item["windowStartTimestamp"] + (j + 1) * MIN,
        )
        for j in range(64)
    ]
    return p


def check(folder, save=False):
    target = folder / "receiver.sqlite"
    now = [NOW]
    with serve(None, app=mock_app(target), level="warning") as receiver:

        def factory():
            return create_app(
                db=folder / "service.sqlite",
                backup=True,
                current_turn=True,
                clock=lambda: now[0],
                send=lambda m: receiver.post("/signals", json=m).status_code,
            )

        body = ready()
        with serve(None, app=factory(), level="warning") as client:
            assert (
                client.get("/health").is_success and client.get("/v1/ready").is_success
            )
            valid = client.post("/v1/windows", json=body).json()["items"][0]
            assert valid["status"] == "OK", valid
            assert valid["predicted_turn_state"] in valid["state_probabilities"]
            assert valid["predicted_turn_event"] in valid["event_probabilities"]
            assert len(valid["results"]) == 2
            assert (
                valid["results"][1]["event_timestamp"]
                == body["items"][0]["windowEndTimestamp"]
            )
            bad = deepcopy(body)
            bad["items"][0]["features"].pop()
            invalid = client.post("/v1/windows", json=bad).json()["items"][0]
            assert invalid["reason"] == "SHAPE"
            warm = deepcopy(body)
            warm["items"] = [dict(symbol="W", state="WARMUP", reason="gap_detected")]
            waiting = client.post("/v1/windows", json=warm).json()["items"][0]
            assert waiting["reason"] == "WARMUP"
            now[0] += 2 * MIN
            stale = client.post("/v1/windows", json=body).json()["items"][0]
            assert stale["reason"] == "STALE"
        now[0] = NOW
        with serve(None, app=factory(), level="warning") as client:
            dup = client.post("/v1/windows", json=body).json()["items"][0]
            assert dup["reason"] == "DUPLICATE"
            assert receiver.get("/signals").json() == valid["results"]
        if save:
            write(Path("fixtures/acceptance.json"), body)
            write(
                Path("fixtures/acceptance-results.json"),
                dict(
                    ok=valid,
                    warmup=waiting,
                    invalid=invalid,
                    stale=stale,
                    duplicate=dup,
                ),
            )
        print(
            "Two predictions delivered once. WARMUP, invalid data, stale data and restart verified."
        )


if __name__ == "__main__":
    import sys

    with tempfile.TemporaryDirectory() as root:
        check(Path(root), "--write-fixture" in sys.argv)
