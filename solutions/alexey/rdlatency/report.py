"""Russian replay report, generated from aggregate measurements only."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from html import escape
import sys
from src.common import read

TITLES = {
    'original_clean':'Для сдачи · без RD', 'original':'Исходная с RD',
    '46_clean':'Алексей · 35 без RD', '46_RD':'Алексей · 46 с RD',
    'V97_clean':'Команда · 78 без RD', 'V97_RD':'Команда · 97 с RD',
    '97_RD':'Реконструкция · 97', '97_clean':'Реконструкция без RD',
    'stack20':'Владимир · dec20', 'anna':'Анна · направление',
    'automatic':'Авторезерв 97 / 78', 'auto35':'Авторезерв 97 / 35',
    'neutral':'Всегда нейтрально', 'shadow17':'Модель за 17.12',
    'pilot':'Пилот 17.12', 'personal':'Порог монеты', 'regime':'Режим рынка',
    'regime_side':'Режим + RD', 'regime_backup':'Режим + резерв',
    'dynamic':'Динамический ансамбль', 'guard_split':'Резерв без RD', 'guard_side':'RD для стороны',
    'hybrid':'Гибрид', 'filter_only':'97 + фильтр', 'blend':'Ансамбль 25 / 75',
    'blend_clean':'Ансамбль без RD','auto46':'Автопороги','auto46_clean':'Автопороги без RD',
    'turn_gate':'Проверка разворотом','turn_gate_clean':'Разворот без RD',
    'anna_gate':'Резерв и разворот Анны','anna_boundary':'Резерв на границе 4ч',
    'pat_all':'Все паттерны','pat_no_rd_all':'Паттерны без RD','pat_candles':'Свечи',
    'pat_indicators':'Индикаторы','pat_levels':'Уровни','pat_shapes':'Фигуры'
}
for target in ('fixed','adaptive'):
    for idx,base in enumerate(('Цена и объём','Цена, объём и RD')):
        for use in (0,1):
            TITLES[f'delay_{target}_{idx}_{use}']=base+(' + задержка' if use else ' · контроль')


def clock(ms):
    return datetime.fromtimestamp(ms/1000,timezone(timedelta(hours=3))).strftime('%d.%m %H:%M:%S')


def f(value, decimals=4, sign=False):
    return format(value,('+' if sign else '')+'.'+str(decimals)+'f').replace('.',',')


def tr(r):
    net=f(r['net'],2,True) if r['closed'] else '—'
    css='up' if r['net']>0 else 'down' if r['net']<0 else ''
    return f"""<tr><td>{escape(TITLES.get(r['model'],r['model']))}</td>
    <td>{f(r['macro_f1'])}</td><td>{r['false']}</td><td>{r['missed']} / {r['events']}</td>
    <td>{r['wins']} / {r['closed']}</td><td>{r['pending']}</td><td class="{css}">{net}</td></tr>"""


def table(items):
    return """<div class="scroll"><table><thead><tr><th>Вариант</th><th>Macro-F1</th>
    <th>Ложные смены</th><th>Пропущено серий</th><th>В плюс / закрыто</th>
    <th>Без итога</th><th>USDT</th></tr></thead><tbody>"""+''.join(tr(r) for r in items)+'</tbody></table></div>'


def section(data, target, title):
    items={r['model']:r for r in data['results'] if r['target']==target}
    controls=[r for k,r in items.items() if k.startswith('delay_')]
    others=sorted([r for k,r in items.items() if not k.startswith('delay_')],key=lambda r:-r['macro_f1'])
    focus=['original_clean','original','46_clean','46_RD','V97_clean','V97_RD','anna','stack20','neutral']
    rows=controls+[items[k] for k in focus]
    info=data['info']
    lines=[]
    for a,b in (controls[:2],controls[2:]):
        name=TITLES[a['model']].split(' · ')[0]
        changed=info['predictions_changed'][b['model']]
        delta=b['macro_f1']-a['macro_f1']
        lines.append(f"""<div class="tile"><b>{name}</b>
            <strong class="{'up' if delta>0 else 'down' if delta<0 else ''}">{f(delta,4,True)} Macro-F1</strong>
            <small>Задержка изменила {changed} из {b['n']} прогнозов</small></div>""")
    return f"""<section><h2>{title}</h2><p>Рост — {rows[0]['up_n']}, снижение — {rows[0]['down_n']}, нейтрально — {rows[0]['n']-rows[0]['up_n']-rows[0]['down_n']}.</p>
    <div class="grid">{''.join(lines)}</div>
    {table(rows)}
    <details><summary>Остальные стратегии</summary>{table([r for r in others if r['model'] not in focus])}</details></section>"""



def snapshot(snapshot_data):
    d=snapshot_data
    x=d['active']
    header=f"""<section><h2>Онлайн с {clock(d['start'])} МСК</h2>
    <p>Срез на {clock(d['asof'])}. Подтверждено {d['n']} из {x['n']} прогнозов.
    Разных минут с подтверждёнными исходами — {d['verified_minutes']}. Медиана времени расчёта — {f(x['median_ms']/1000,3)} с.
    Прогнозы зафиксированы до получения следующих свечей. У каждого варианта отдельный виртуальный счёт.</p>"""
    if not d['n']:
        return header+'<p>Идёт накопление исходов. Через десять закрытых свечей можно проверить направление.</p></section>'
    html=[header]
    for view,title in [('latency_fixed','Фиксированный порог'),('latency','Адаптивный порог')]:
        models=d['predictions'][view]
        show=[dict(r,model=r['name'],macro_f1=r['f1'],false=r['falseCount'],
                   pending=r['orders']+r['opened']+r['unpriced']) for r in models
              if r['name'].startswith('delay_') or r['name'] in ('original_clean','46_clean','anna','stack20')]
        html.append('<h3>'+title+'</h3>'+table(show))
    return ''.join(html)+'</section>'


def bias(d):
    v=d['replay']
    return f"""<section><h2>Что изменилось в сигналах</h2>
    <p>На записи с фиксированным порогом модель на ценах и объёме выбрала снижение {v['delay_fixed_0_0']['down']} раз.
    После добавления задержки — {v['delay_fixed_0_1']['down']} раз. Всего было {v['n']} сигналов, включая нейтральные.
    Вариант, который также учитывает значение RD, изменил число прогнозов снижения с {v['delay_fixed_1_0']['down']} до {v['delay_fixed_1_1']['down']}.</p>
    <p>После нормировки {v['high']} значений задержки достигли верхнего ограничения, ещё {v['low']} — нижнего.
    Поэтому на этих данных признак часто даёт одинаковую поправку разным окнам. Нужен более длинный период для оценки устойчивости.</p></section>"""

def main(root):
    out=root/'outputs/RD-latency'
    data=read(out/'replay.json')
    m=data['info']
    train=m['training']
    extra=''
    if (out/'live.json').exists():
        view=read(out/'live.json')
        if view['start']==m['live']:
            extra=bias(view)+snapshot(view)
    txt=f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MarketScreener · задержка RD</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#0b111b;color:#e9f1fb;font:15px/1.53 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}}
main{{margin:auto;max-width:1180px;padding:32px 22px}}a,summary{{color:#91befd;cursor:pointer}}h1{{font-size:clamp(26px,4vw,36px);line-height:1.16;margin:12px 0}}h2{{margin:0 0 8px;font-size:21px}}
p,small{{color:#b4c6d9}}p{{margin:8px 0 14px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr));gap:12px;margin:12px 0}}
section,.tile{{border-radius:13px;border:1px solid #29394e;padding:22px;background:#111b29;margin:18px 0}}.tile{{background:#17273a;padding:15px;margin:0}}
strong{{display:block;font-size:22px;margin:5px 0}}.up{{color:#56e6bf}}.down{{color:#ff93a1}}.tag{{color:#f7ce89}}header{{display:flex;gap:14px;justify-content:space-between;align-items:center;flex-wrap:wrap}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:14px;min-width:860px;width:100%}}td,th{{text-align:right;padding:10px 8px;border-bottom:1px solid #263449;white-space:nowrap}}th{{font-size:12px;color:#99b2cd}}tr>*:first-child{{text-align:left}}section>.scroll tbody tr:nth-child(2),section>.scroll tbody tr:nth-child(4){{background:#192d3e}}summary{{padding-top:14px}}code{{color:#8fdbca}}@media(max-width:670px){{section,main{{padding:12px}}}}
</style>
<main><header><b class="up">MARKETSCREENER · 19.12.2026</b><a href="http://127.0.0.1:8797/?view=rd#latency_fixed">Открыть онлайн-сравнение</a></header>
<h1>Помогает ли время расчёта RD?</h1>
<p>Пересчёт записи API с {clock(m['start'])} до {clock(m['stop'])} МСК. Цены для проверки и выхода из сделок учтены по {clock(m['asof'])}. Онлайн-прогнозы от {clock(m['live'])} ведутся отдельно.</p>
<div class="grid"><div class="tile">Обучение · 18 декабря<strong>{train['n']} окон</strong><small>Разных минут — {train['minutes']}, монет — {train['symbols']}</small></div>
<div class="tile">Проверка · 19 декабря<strong>{m['n']} из {m['issued']} окон</strong><small>Разных минут — {m['minutes']}, монет — {m['symbols']}</small></div>
<div class="tile">Медиана задержки<strong>{f(train['ms'][1]/1000,3)} → {f(m['quantiles'][1]/1000,3)} с</strong><small>Обучение → утренний поток</small></div></div>
<section><h2>Как сравнивать строки</h2><p>В каждой паре один и тот же базовый прогноз и одинаковая логистическая регрессия для его корректировки. Вторая строка добавляет один признак — время от получения данных до расчёта RD. Обе версии обучены на одинаковых окнах. Изменение качества измеряем относительно первой строки в паре.</p>
<p class="tag">В {m['above']} из {m['issued']} утренних окон время расчёта превысило максимум обучения ({f(train['ms'][3]/1000,3)} с). Окна соседних минут перекрываются. Выводы по этому периоду предварительные.</p></section>
{section(data,'fixed','1. Направление · порог 0,2%')}
{section(data,'adaptive','2. Направление · адаптивный порог')}
{extra}
<section><h2>Методика</h2><p>Использовано <code>computedAt − receivedAt</code> последней закрытой свечи в первом полученном окне. В интервал может входить ожидание очереди. Время после закрытия свечи и длительность HTTP-запроса измеряются отдельно. На вход подаётся логарифм единицы плюс задержка в секундах, нормированный на обучении и ограниченный тремя стандартными отклонениями.</p>
<p>Фиксированная разметка требует семи закрытий за границей 0,2% за десять минут, включая последнее. У адаптивной граница зависит от волатильности и шага цены. Для обеих целей прогнозы на одной минуте сравниваются по одной и той же монете. Ложная смена — переключение при неизменной метке. Серия пропущена, если правильной стороны не было ни разу.</p>
<p>Виртуальный вход на 100 USDT по открытию t+2, выход по открытию t+12. Комиссия 0,06% и проскальзывание 0,02% списываются на каждой стороне. Повторный вход на том же инструменте до выхода запрещён. В итог входят только закрытые сделки. Позиции без цены выхода и ожидающие исполнения показаны отдельно. Общего лимита капитала, финансирования, ликвидаций и реальных ордеров нет.</p></section></main></html>"""
    (out/'report.html').write_text(txt,'utf8')
    dest=root/'outputs/Live97/rd-latency.html'
    stage=dest.with_suffix('.tmp')
    stage.write_text(txt,'utf8')
    stage.replace(dest)


if __name__=='__main__':
    main(Path(sys.argv[1]))
