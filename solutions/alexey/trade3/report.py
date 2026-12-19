"""Verify archived controls and publish a standalone, local comparison."""

from pathlib import Path
import sys
import json
import shutil
import pandas as pd
import numpy as np
from economic.policy import PARENTS
from economic.report import METHODS, PERIODS as EARLIER
from .policy import KINDS
from .evaluate import ALL

PERIODS = {
    **EARLIER,
    "dec16": "16 декабря · переходный день",
    "dec16plus": "16–17 декабря · включая переход",
    "dec18_trade": "18 декабря · до 21:45 МСК",
    "dec18_trade_anna": "18 декабря · с Анной до 21:45",
}
MAJOR = (
    "july",
    "sep",
    "oct",
    "dec13_15",
    "dec16",
    "dec17",
    "dec16plus",
    "dec18_trade",
    "dec18_trade_anna",
)
ORDER = (*MAJOR, *(k for k in PERIODS if k not in MAJOR))


def december(w, data):
    from regime3.evaluate import periods

    with np.load(w / "hybrid/dec-replay.npz") as raw:
        s, t, y = raw["s"], raw["t"], raw["y"]
        masks = periods("dec", t, s, y, None)
        rows = []
        for k in ("automatic", "V97_RD", "V97_clean"):
            z = raw[k]
            for label, mask in masks.items():
                m = mask & (y != 0)
                hit = (z[m] == y[m]).mean()
                wrong = (z[m] == -y[m]).mean()
                flat = (z[m] == 0).mean()
                assert np.isclose(hit + wrong + flat, 1.0)
                a = data[
                    (data.period == label) & (data.model == k) & (data.kind == "raw")
                ].iloc[0]
                assert mask.sum() == a.n
                rows.append(
                    dict(
                        period=label,
                        model=k,
                        n=int(a.n),
                        symbols=int(a.symbols),
                        macro_f1=a.macro_f1,
                        price_move_share=m.sum() / mask.sum(),
                        hit_on_moves=hit,
                        wrong_on_moves=wrong,
                        neutral_on_moves=flat,
                        miss_rate=a.miss_rate,
                        false_1000=a.false_1000,
                        net=a.net,
                    )
                )
    return pd.DataFrame(rows)


def build(w):
    out = w.parent / "outputs/Trade3"
    out.mkdir(exist_ok=True, parents=True)

    def concat(suffix):
        return pd.concat(
            [
                pd.read_csv(w / "trade3" / (part + "-" + suffix + ".csv"))
                for part in ALL
            ],
            ignore_index=True,
        )

    data = concat("scores")
    series = concat("timeline")
    models = concat("coefficients")
    assert set(data.period) == set(PERIODS)
    assert not data.duplicated(["period", "model", "kind"]).any()
    assert data.groupby(["period", "model"]).size().eq(len(KINDS)).all()
    assert data.groupby("period").n.nunique().max() == 1
    old = pd.read_csv(out.parent / "EconomicFilter/comparison.csv")
    for kind in ("raw", "eco"):
        z = data[data.kind == kind].merge(
            old, on=["period", "model"], validate="one_to_one"
        )
        assert len(z) == len(old)
        for k in (
            "n",
            "macro_f1",
            "false",
            "missed",
            "trades",
            "net",
            "costs",
            "unpriced",
            "wins",
            "drawdown",
        ):
            np.testing.assert_allclose(z[k], z[kind + "_" + k], atol=1.0e-7, rtol=0)
    data["name"] = data.model.map(METHODS)
    data["overlap"] = data.merge(
        old[["model", "period", "overlap"]],
        on=["model", "period"],
        how="left",
        validate="many_to_one",
    ).overlap.eq(True)
    index = data.set_index(["period", "model"])
    for k in [
        "net",
        "macro_f1",
        "false",
        "false_1000",
        "missed",
        "miss_rate",
        "costs",
        "trades",
        "per100",
    ]:
        for kind in ["raw", "eco"]:
            ref = index[index.kind == kind][k]
            data["vs_" + kind + "_" + k] = (
                data[k].values - ref.reindex(index.index).values
            )
    data["size_gain"] = data.net - data.equal_size_net
    assert (data.vs_raw_false == data.added - data.removed).all()
    assert (data.vs_raw_missed >= 0).all()
    scaled = data[data.kind == "scaled"]
    assert (
        (
            scaled[
                ["vs_raw_false", "vs_raw_missed", "vs_raw_trades", "vs_raw_macro_f1"]
            ]
            == 0
        )
        .all()
        .all()
    )
    assert scaled.mean_size.dropna().between(25, 100).all()
    for name, q in [
        ("comparison", data),
        ("timeline", series),
        ("coefficients", models),
    ]:
        q.to_csv(
            out / (name + ".csv"),
            encoding="utf-8-sig",
            float_format="%.9f",
            index=False,
        )
    diagnostic = december(w, data)
    diagnostic.to_csv(
        out / "december.csv", index=False, float_format="%.9f", encoding="utf-8-sig"
    )
    page = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    content = {
        "diagnostic": diagnostic,
        "periods": {k: PERIODS[k] for k in ORDER},
        "names": {k: METHODS[k] for k in PARENTS},
        "rows": data[
            "period model kind n events false false_1000 missed miss_rate macro_f1 trades wins unpriced per100 mean_size costs net drawdown equal_size_net size_gain signals warmup overlap removed added".split()
        ],
        "points": series[
            series.part.isin(["july", "sep", "oct", "dec", "live_trade"])
            & (series.kind != "scaled")
        ][
            [
                "part",
                "utc",
                "model",
                "kind",
                "events",
                "miss_rate",
                "pairs",
                "false_1000",
            ]
        ],
    }
    for k, v in content.items():
        raw = (
            v.to_json(orient="records", double_precision=8)
            if isinstance(v, pd.DataFrame)
            else json.dumps(v, ensure_ascii=False)
        )
        page = page.replace("__" + k + "__", raw.replace("<", r"\u003c"))
    (out / "comparison.html").write_text(page, encoding="utf8")
    dest = out.parent / "Live97"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(out / "comparison.html", dest / "trade3.html")
    print(
        "Archived controls",
        len(old) * 2,
        "rows",
        len(data),
        "intervals",
        len(series),
        "models",
        len(models),
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
