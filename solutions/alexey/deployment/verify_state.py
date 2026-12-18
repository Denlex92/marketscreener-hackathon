"""Compare the released serving path with the offline OHLCV validation arrays."""

import tempfile, sys
from pathlib import Path
import numpy as np
from src.common import DATA, M, MIN, read, digest
from src.service.unified import create_app
from src.service.adapter import DSBatch
from deployment.check_adapter import packet
from src.features.builder import build
from src.turn_now import inputs
from src.extended.models import release, BACKUP, probability


def verify(home):
    files = home / "features/validation"
    signature = read(M / "validation.json")["samples_sha256"]

    def fetch(k):
        file = files / (k + ".npy")
        assert digest(file) == signature[k]
        return np.load(file, mmap_mode="r")

    sid, t, x = map(fetch, ("symbol", "timestamp", "X"))
    symbols = list(read(M / "dataset-manifest.json")["symbols"])
    _, ids = np.unique(sid, return_index=True)
    b = release(backup=True)[BACKUP]
    probs = probability(b, x[ids][:, b["main_indices"]])
    with tempfile.TemporaryDirectory() as tmp:
        now = [0]
        app = create_app(
            db=Path(tmp) / "verify.sqlite",
            clock=lambda: now[0],
            backup=True,
            current_turn=True,
        )
        engine = app.state.engine
        for j, i in enumerate(ids):
            sym = symbols[sid[i]]
            a = np.load(home / "processed" / (sym + ".npy"))
            end = np.searchsorted(a[:, 0], t[i]) + 1
            win = a[end - 64 : end, 1:]
            np.testing.assert_array_equal(build(win)[0], x[i])
            now[0] = int(t[i]) + MIN + 1000
            raw = packet(now[0], sym)
            raw["items"][0]["features"] = win.tolist()
            batch = DSBatch.model_validate(raw)
            result = engine.item(batch, batch.items[0])
            assert result["status"] == "OK", result
            np.testing.assert_allclose(
                list(result["state_probabilities"].values()),
                probs[j],
                rtol=0,
                atol=1.0e-12,
            )
            q = probability(engine.models["turn-now"], inputs(win))
            np.testing.assert_allclose(
                list(result["event_probabilities"].values()), q[0], rtol=0, atol=1.0e-12
            )
            assert result["windowEndTimestamp"] == int(t[i])
    print("Offline and service probabilities verified on", len(ids), "instruments")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA)
