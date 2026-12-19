"""Render a self-contained local comparison. No raw candles, no external scripts."""

from pathlib import Path
import json
import sys
import shutil
import pandas as pd

PERIODS = {
    "july": "25–27 июля",
    "sep": "14–30 сентября",
    "oct": "24–27 октября",
    "dec": "13–17 декабря",
    "dec13": "13 декабря",
    "dec13_15": "13–15 декабря",
    "dec16": "16 декабря",
    "dec16plus": "16–17 декабря",
    "dec17": "17 декабря",
}


def report(root):
    folder = root / "work/anna18"
    dest = root / "outputs/Anna18"
    dest.mkdir(exist_ok=True, parents=True)
    parts = ("july", "sep", "oct", "dec")
    data = pd.concat(
        [
            pd.read_csv(folder / (k + suffix))
            for k in parts
            for suffix in ("-scores.csv", "-extra.csv")
        ]
    )
    aligned = pd.concat([pd.read_csv(folder / (k + "-aligned.csv")) for k in parts])
    aligned.to_csv(
        dest / "turn-aligned.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )
    data = data[data.period.isin(PERIODS)].copy()
    assert (
        len(data) == 34 * len(PERIODS)
        and not data.duplicated(["period", "model"]).any()
    )
    assert data.groupby("period").n.nunique().max() == 1
    data["train_overlap"] = (
        data.model.isin(["pilot", "shadow17"])
        & data.period.isin(["dec", "dec17", "dec16plus"])
    ) | (
        data.model.isin(["stack20", "stack_turn", "hybrid", "filter_only"])
        & data.period.isin(["dec", "dec13_15", "dec16", "dec16plus"])
    )
    data["precision"] = 1 - data.error_rate
    data["recall"] = 1 - data.miss_rate
    data.to_csv(
        dest / "comparison.csv", index=False, encoding="utf-8-sig", float_format="%.8f"
    )
    page = Path(__file__).with_name("archive.html").read_text(encoding="utf8")
    page = page.replace(
        "__ROWS__", data.to_json(orient="records", double_precision=8)
    ).replace("__PERIODS__", json.dumps(PERIODS, ensure_ascii=False))
    (dest / "comparison.html").write_text(page, encoding="utf8")
    shutil.copyfile(dest / "comparison.html", root / "outputs/Live97/archive.html")
    print(
        data[data.period.isin(["july", "sep", "oct", "dec13_15", "dec16", "dec17"])]
        .pivot(index="period", columns="model", values="macro_f1")[
            ["anna", "automatic", "stack20", "anna_turn", "stack_turn", "turn"]
        ]
        .round(4)
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
