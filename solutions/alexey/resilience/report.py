"""Local HTML and CSV report from frozen paired results."""

from pathlib import Path
import sys
import pandas as pd

PERIODS = {
    "july": "25–27 июля",
    "sep": "14–30 сентября",
    "oct": "24–27 октября",
    "dec13_15": "13–15 декабря",
    "dec16": "16 декабря",
    "dec17": "17 декабря",
    "2026-12-18": "18 декабря · поток",
}
NAMES = {
    "automatic": "Текущий авторезерв",
    "guard_side": "Новый · сторона по RD",
    "guard_split": "Новый · резерв без RD",
    "guard_mix": "Новый · смешанный знак",
    "guard_scale": "Выбор по разбросу",
    "split": "Два этапа без RD",
    "symmetric": "Зеркальные примеры",
    "recent": "Обучение 16-го без RD",
    "recent_rd": "Обучение 16-го с RD",
    "transfer": "Перенос 25%",
    "weak_rd": "10% прогноза с RD",
    "smooth": "Сглаженный ансамбль",
    "diverse": "Четыре модели без RD",
    "adaptive_cut": "Адаптивный порог",
    "evidence": "Контроль по исходам",
    "evidence_cut": "Контроль и автопорог",
    "evidence_diverse": "Контроль и 4 модели",
    "side_rd": "Только сторона по RD",
    "side_mix": "Смешанный знак",
    "V97_RD": "97 с RD",
    "V97_clean": "78 без RD",
    "46_clean": "35 без RD",
    "stack20": "Владимир · dec20",
    "anna": "Анна · 43",
}


def num(x, n=3):
    return "—" if pd.isna(x) else f"{x:,.{n}f}".replace(",", " ").replace(".", ",")


def table(head, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{x}</th>" for x in head)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows
        )
        + "</tbody></table></div>"
    )


def main(out):
    parts = ["july", "sep", "oct", "dec"]
    data = pd.concat(
        [
            pd.read_csv(out / (name + ".csv"))
            for name in parts + ["extra-" + x for x in parts] + ["2026-12-18"]
        ],
        ignore_index=True,
    )
    assert (
        not data.duplicated(["period", "model"]).any()
        and data.groupby("period").n.nunique().max() == 1
    )
    data["model_ru"] = data.model.map(NAMES)
    assert data.model_ru.notna().all()
    data["train_overlap"] = data.model.eq("stack20") & data.period.isin(
        ["dec13_15", "dec13_15_matched", "dec16"]
    )
    data.to_csv(
        out / "comparison.csv", index=False, encoding="utf-8-sig", float_format="%.8f"
    )
    lag = pd.concat([pd.read_csv(out / f"lag-{k}.csv") for k in ["oct", "dec"]])
    lag.to_csv(out / "delays.csv", index=False, encoding="utf-8-sig")
    h = [
        """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MarketScreener · Проверка RD</title>
<style>
*{box-sizing:border-box}body{max-width:1180px;padding:24px;margin:auto;background:#f4f6fb;color:#142747;font:16px/1.5 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}header{background:#122c49;color:white;border-radius:20px;padding:24px 30px}small{color:#89dfd1;letter-spacing:1px}h1{font-size:clamp(22px,4vw,36px);line-height:1.16;margin:12px 0}h2{font-size:22px;margin:26px 0 10px}p{max-width:950px}article,details{padding:16px 20px;margin-top:12px;border-radius:14px;background:white}summary{cursor:pointer;font-weight:600}.scroll{overflow:auto}table{width:100%;border-spacing:0;font-size:14px;white-space:nowrap}td,th{padding:9px 10px;border-bottom:1px solid #e8ecf1;text-align:right}th{font-size:13px;color:#57708a}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:white}tr:hover td{background:#edf4ff}.flag{color:#9c4a0f;background:#fff2df;padding:14px 18px;border-radius:12px}b{color:#046a60}.bar{width:90px;display:inline-block;background:#e8f0f3;text-align:left;height:8px;margin-right:8px;border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:#879dbb}.bar.new i{background:#198a82}a{color:#2d55aa}@media print{body{padding:0}td,th{padding:4px;font-size:10px}article{break-inside:avoid}}
</style><header><small>MARKETSCREENER · 1 МИН · 18 ДЕКАБРЯ 2026</small><h1>Что помогает при изменении RD</h1>
В обычном режиме работает модель на 97 признаках. Когда её прогноз перестаёт совпадать с движениями рынка или становится слишком резким, силу сигнала определяют цена и объём. Старая модель подсказывает только сторону.</header>
<h2>Качество направления · Macro-F1</h2><article>"""
    ]
    rows = []

    def bar(x, style):
        return (
            f'<span class="bar {style}"><i style="width:{100 * x:.1f}%"></i></span>'
            + num(x, 4)
        )

    for k, title in PERIODS.items():
        a = data[data.period == k].set_index("model")
        base = a.loc["automatic"]
        g = a.loc["guard_side"]
        rows.append(
            [
                title,
                num(g.n, 0),
                bar(base.macro_f1, ""),
                bar(g.macro_f1, "new"),
                num(g.delta_macro_f1, 4),
                f"{num(g.ci_lo)} … {num(g.ci_hi)}",
                num(100 * g.rd_share, 1) + "%",
            ]
        )
    h.append(
        table(
            [
                "Период",
                "Окон",
                "Сейчас",
                "Новый",
                "Разница",
                "95% интервал разницы",
                "Полный режим",
            ],
            rows,
        )
    )
    h.append("""<p>Полный режим показывает долю окон, где сохранён исходный прогноз модели с RD. Для оценки разброса 2 000 раз пересобрали выборку по инструментам, сохраняя временные ряды целиком. Интервалы не учитывают перебор вариантов и зависимость между монетами.</p></article>
<p class="flag">18 декабря доступно 330 окон, 10 монет и 69 разных минут с перерывом. Все 25 верных ненулевых прогнозов нового варианта пришлись на AKE. Без AKE текущая модель получает 0,306, новый вариант — 0,284. Доказательств стабильного улучшения пока нет.</p>
<h2>Что изменилось на практике</h2><article>""")
    rows = []
    for k in ["dec13_15", "dec16", "dec17", "2026-12-18"]:
        for m in ["automatic", "guard_side", "guard_split"]:
            v = data[(data.period == k) & (data.model == m)].iloc[0]
            rows.append(
                [
                    PERIODS[k],
                    NAMES[m],
                    num(v.false_1000, 1),
                    f"{int(v.missed)} из {int(v.events)}",
                    num(v.precision * 100, 1) + "%",
                    num(v.net, 2),
                    num(v.unpriced, 0),
                ]
            )
    h.append(
        table(
            [
                "Период",
                "Вариант",
                "Ложные / 1 тыс.",
                "Пропущено",
                "Точность сигналов",
                "Итог USDT",
                "Без выхода",
            ],
            rows,
        )
    )
    h.append("""<p>Ложная смена — прогноз изменился при прежней метке. Пропущено движение, если ни в одну минуту серии модель не указала верную сторону. Точность сигналов считается среди ненулевых ответов. 16 декабря снижение числа ложных смен сопровождалось ростом убытка.</p>
<p>Виртуальная позиция 100 USDT на инструмент. Вход на открытии t+2, выход на t+12. Затраты по 0,08% с каждой стороны. Итог только по закрытым позициям. Без цены выхода или объёма дальнейшие входы по инструменту блокируются, поэтому суммарный результат неполный.</p></article>
<h2>Задержка RD · Macro-F1</h2><article>""")
    rows = []
    for k in ("oct", "dec13_15", "dec16", "dec17"):
        for m in ("automatic", "guard_side", "guard_split"):
            q = lag[(lag.period == k) & (lag.model == m)].sort_values("lag")
            assert q.lag.tolist() == [0, 1, 3, 5, 10]
            rows.append(
                [PERIODS[k], NAMES[m], num(q.n.iloc[0], 0)]
                + [num(x) for x in q.macro_f1]
            )
    h.append(
        table(
            ["Период", "Вариант", "Окон", "0 мин", "1 мин", "3 мин", "5 мин", "10 мин"],
            rows,
        )
    )
    h.append("""<p>Сдвигали только 19 признаков RD, сохраняя цены и время. Внутри теста остаются одинаковые окна с десятью предыдущими минутами. Алгоритму не сообщали о задержке. Тест проверяет устаревшие данные, а не воспроизводит новую формулу RD.</p></article>
<h2>Все варианты по периодам</h2><p>Раскройте нужную строку. Июль и сентябрь проверяют перенос назад. Данные 16 и 17 декабря использовались для анализа и выбора гипотез. Модели, обученные на 16 декабря, оцениваются с 17-го. Звёздочка означает пересечение с обучением или настройкой dec20. Воспроизведение 18 декабря опирается на записи до 20:45 МСК, без изменения рабочего сервиса.</p>""")
    for k, title in list(PERIODS.items()) + [
        ("dec13_15_matched", "13–15 декабря · общие монеты"),
        ("dec17_matched", "17 декабря · общие монеты"),
    ]:
        h.append("<details><summary>" + title + "</summary>")
        rows = []
        for r in (
            data[data.period == k].sort_values("macro_f1", ascending=False).itertuples()
        ):
            name = r.model_ru + (" *" if r.train_overlap else "")
            if r.model in ["guard_side", "automatic"]:
                name = "<b>" + name + "</b>"
            rows.append(
                [
                    name,
                    num(r.macro_f1, 4),
                    num(r.false_1000, 1),
                    num(r.miss_rate * 100, 1) + "%",
                    num(r.signals, 0),
                    num(r.trades, 0),
                    num(r.net, 2),
                    num(r.drawdown, 2),
                ]
            )
        h.append(
            table(
                [
                    "Модель",
                    "Macro-F1",
                    "Ложные / 1 тыс.",
                    "Пропуск",
                    "Сигналов",
                    "Закрыто",
                    "Итог USDT",
                    "Просадка",
                ],
                rows,
            )
        )
        h.append("</details>")
    h.append(
        '<p><a href="comparison.csv">Все результаты CSV</a> · <a href="delays.csv">Задержки CSV</a> · <a href="influence-2026-12-18.csv">Отдельные монеты CSV</a></p></html>'
    )
    (out / "report.html").write_text("".join(h), encoding="utf8")
    print(len(data), len(lag))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
