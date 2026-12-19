"""Build the standalone and localhost reports from the same paired evaluations."""

from pathlib import Path
import sys
import json
import shutil
import numpy as np
import pandas as pd

PERIODS = {
    "july": "25–27 июля",
    "sep": "14–30 сентября",
    "oct": "24–27 октября",
    "dec13_15": "13–15 декабря",
    "dec16": "16 декабря",
    "dec17": "17 декабря",
    "dec18_now": "18 декабря · до 21:13 МСК",
    "dec18_shared": "18 декабря · с Анной до 21:13",
    "dec18_full": "18 декабря · до 20:58 МСК",
    "dec18": "18 декабря · первые 330 окон",
    "dec18_anna": "18 декабря · общие с Анной",
    "dec18_late": "18 декабря · последние 78 окон",
    "dec13": "13 декабря",
    "dec16plus": "16–17 декабря",
    "dec": "13–17 декабря",
    "dec13_15_matched": "13–15 декабря · общие монеты",
    "dec17_matched": "17 декабря · общие монеты",
}
METHODS = {
    "regime_side": "Режим + RD",
    "regime_backup": "Режим + RD · резерв",
    "fixed_side": "RD · постоянный порог",
    "regime": "Режим рынка",
    "personal": "Порог монеты",
    "dynamic": "Динамический ансамбль",
    "automatic": "Авторезерв 97 / 78",
    "guard_side": "RD · только сторона",
    "guard_split": "RD · чистый резерв",
    "anna": "Анна · 43",
    "stack20": "Владимир · dec20",
    "46_clean": "Алексей · 35 без RD",
    "46_RD": "Алексей · 46",
    "V97_RD": "Команда · 97",
    "V97_clean": "Команда · 78 без RD",
    "97_clean": "Реконструкция без RD",
    "97_RD": "Реконструкция · 97",
    "original": "Исходная",
    "auto46": "Автопороги",
    "blend": "Ансамбль 25 / 75",
    "turn_gate": "Проверка разворота",
    "auto35": "Авторезерв 97 / 35",
    "filter_only": "97 + фильтр",
    "hybrid": "Гибрид 97 + dec20",
    "anna_gate": "Подтверждение Анны",
    "anna_boundary": "Резерв каждые 4ч",
    "pilot": "Пилот 17.12",
    "shadow17": "17.12 · полный день",
    "pat_all": "Все паттерны",
    "pat_candles": "Свечи",
    "pat_shapes": "Фигуры",
    "pat_levels": "Уровни",
    "pat_indicators": "Индикаторы",
    "pat_no_rd_all": "Паттерны без RD",
}
for k in ("original", "auto46", "blend", "turn_gate"):
    METHODS[k + "_clean"] = METHODS[k] + " без RD"


def build(w):
    g = w / "regime-side"
    out = w.parent / "outputs/RegimeSide"
    parts = ["july", "sep", "oct", "dec", "live", "live_plus", "live_now"]

    def concat(suffix, subset=parts):
        return pd.concat(
            [pd.read_csv(g / (k + "-" + suffix + ".csv")) for k in subset],
            ignore_index=True,
        )

    data = concat("scores")
    old = pd.read_csv(out.parent / "Anna18/comparison.csv").query("task=='direction'")
    common = old.merge(data, on=["period", "model"], suffixes=("_old", ""))
    for field in ("n", "macro_f1", "false_1000", "miss_rate", "net"):
        np.testing.assert_allclose(
            common[field + "_old"], common[field], atol=1e-7, rtol=0
        )
    # The existing 30-way comparisons have identical keys and paper trading rules.
    old = old[
        ~old.set_index(["period", "model"]).index.isin(
            common.set_index(["period", "model"]).index
        )
    ]
    baseline = data[data.model == "automatic"].set_index("period")
    for k in ("minutes", "calibrated"):
        old[k] = old.period.map(baseline[k])
    for k in ("macro_f1", "miss_rate", "false_1000", "net"):
        old["delta_" + k] = old[k] - old.period.map(baseline[k])
    data = pd.concat([data, old.reindex(columns=data.columns)], ignore_index=True)
    data["overlap"] = (
        data.model.isin(["pilot", "shadow17"])
        & data.period.isin(["dec", "dec17", "dec16plus", "dec17_matched"])
    ) | (
        data.model.isin(["stack20", "filter_only", "hybrid", "dynamic"])
        & data.period.isin(
            ["dec", "dec13_15", "dec13_15_matched", "dec16", "dec16plus"]
        )
    )
    data["name"] = data.model.map(METHODS)
    assert data.name.notna().all()
    assert (
        data.groupby("period").n.nunique().max() == 1
        and not data.duplicated(["period", "model"]).any()
    )
    assert set(data.period) == set(PERIODS)
    changes = pd.read_csv(out / "events.csv")
    for row in changes.itertuples():
        cur = data[(data.model == row.variant) & (data.period == row.period)].iloc[0]
        ref = data[(data.model == row.control) & (data.period == row.period)].iloc[0]
        assert ref["false"] == row.old_false and ref.missed == row.old_missed
        assert row.old_false - row.removed + row.added == cur["false"]
        assert row.old_missed - row.recovered + row.lost == cur.missed
    series = concat("series")
    modes = concat("mode")
    tickers = concat("ticker", ("dec", "live", "live_plus", "live_now"))
    for filename, frame in [
        ("comparison", data),
        ("timeline", series),
        ("regimes", modes),
        ("tickers", tickers),
    ]:
        frame.to_csv(
            out / (filename + ".csv"),
            encoding="utf-8-sig",
            float_format="%.8f",
            index=False,
        )
    page = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    content = {
        "periods": PERIODS,
        "models": METHODS,
        "metrics": data,
        "events": changes,
        "trend": series[
            series.model.isin(
                [
                    "automatic",
                    "regime_side",
                    "regime_backup",
                    "regime",
                    "guard_side",
                    "fixed_side",
                ]
            )
        ],
        "modes": modes,
        "exclusions": tickers.loc[
            (tickers.group == "without")
            & tickers.model.isin(
                ["automatic", "regime_side", "regime_backup", "regime", "guard_side"]
            ),
            [
                "period",
                "ticker",
                "model",
                "n",
                "macro_f1",
                "events",
                "missed",
                "false_1000",
            ],
        ],
    }
    for key, v in content.items():
        page = page.replace(
            "__" + key + "__",
            v.to_json(orient="records", double_precision=7).replace("<", r"\u003c")
            if isinstance(v, pd.DataFrame)
            else json.dumps(v, ensure_ascii=False),
        )
    (out / "comparison.html").write_text(page, encoding="utf8")
    shutil.copyfile(out / "comparison.html", out.parent / "Live97/regime-side.html")
    print(data.groupby("period").size().to_dict(), len(changes))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
