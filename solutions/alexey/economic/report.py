"""Build the portable paired report. Check all previous common scoring rows."""

from pathlib import Path
import sys
import json
import shutil
import numpy as np
import pandas as pd
from regime3.report import METHODS, PERIODS as PRIOR
from .policy import PARENTS
from .data import PARTS

PERIODS = {
    **PRIOR,
    "dec18_cost": "18 декабря · до 21:29 МСК",
    "dec18_cost_anna": "18 декабря · с Анной до 21:29",
}
MAIN_DATES = (
    "july",
    "sep",
    "oct",
    "dec13_15",
    "dec16",
    "dec17",
    "dec16plus",
    "dec18_cost",
    "dec18_cost_anna",
)
ORDER = (*MAIN_DATES, *(k for k in PERIODS if k not in MAIN_DATES))


def report(w):
    out = w.parent / "outputs/EconomicFilter"
    out.mkdir(exist_ok=True, parents=True)

    def concat(name):
        return pd.concat(
            [pd.read_csv(w / "econ" / (p + "-" + name + ".csv")) for p in PARTS],
            ignore_index=True,
        )

    a = concat("scores")
    series = concat("timeline")
    assert set(a.period) == set(PERIODS)
    assert (
        not a.duplicated(["period", "model"]).any()
        and a.groupby("period").raw_n.nunique().max() == 1
    )
    assert (a.eco_signals <= a.raw_signals).all() and (
        a.eco_missed >= a.raw_missed
    ).all()
    assert (a.eco_false == a.raw_false - a.removed + a.added).all()
    assert (a.raw_events == a.eco_events).all()
    a["name"] = a.model.map(METHODS)
    a["overlap"] = (
        a.model.isin(["pilot", "shadow17"])
        & a.period.isin(["dec", "dec17", "dec16plus", "dec17_matched"])
    ) | (
        a.model.isin(["stack20", "filter_only", "hybrid", "dynamic"])
        & a.period.isin(["dec", "dec13_15", "dec13_15_matched", "dec16", "dec16plus"])
    )
    a["below_cost"] = a.raw_signals - a.eco_signals - a.warmup
    assert (a.below_cost >= 0).all()
    a["per_trade_delta"] = a.eco_per_trade - a.raw_per_trade
    previous = pd.read_csv(out.parent / "RegimeSide/comparison.csv")
    old = previous[previous.model.isin(PARENTS)]
    check = old.merge(a, on=["model", "period"], validate="one_to_one")
    assert len(check) == len(old)
    for k in [
        "n",
        "macro_f1",
        "false",
        "missed",
        "signals",
        "net",
        "costs",
        "trades",
        "wins",
        "unpriced",
        "drawdown",
    ]:
        np.testing.assert_allclose(check[k], check["raw_" + k], atol=1.0e-7, rtol=0)
    for name, q in [("comparison", a), ("timeline", series)]:
        q.to_csv(
            out / (name + ".csv"),
            encoding="utf-8-sig",
            float_format="%.9f",
            index=False,
        )
    page = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    content = {
        "periods": {k: PERIODS[k] for k in ORDER},
        "names": {k: METHODS[k] for k in PARENTS},
        "rows": a.drop(
            columns=[
                "raw_down",
                "raw_up",
                "raw_neutral",
                "eco_down",
                "eco_up",
                "eco_neutral",
            ]
        ),
        "points": series[series.part.isin(["july", "sep", "oct", "dec", "live_cost"])][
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
    shutil.copyfile(out / "comparison.html", dest / "economics.html")
    print(
        "Verified",
        len(check),
        "prior rows,",
        len(a),
        "pairs,",
        len(series),
        "time samples",
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
