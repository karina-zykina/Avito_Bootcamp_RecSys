"""Оценка 09 на одних и тех же списках с двумя правилами учета новых товаров."""
import json
import time

import numpy as np
import psutil

from .listwise import EPOCHS, SEEDS, fit_ensemble
from .metrics import IDEAL, evaluate
from .monitor import run
from .runtime import WORK, compile_one
from .slices import load, prepare


def audited_targets(d, sample):
    a = np.loadtxt(WORK/f'gap_d{d}.txt', dtype=np.int64, ndmin=2)
    h = a[:, 0].astype(np.uint32)*np.uint32(2654435761)
    return a[(h % abs(sample) == 0) == (sample > 0)]


def include_unseen(q, metrics, audit_rows):
    """Дополняем только знаменатели. Уже известные цели определяет снимок
    на T, даже если у сообщения затем изменилась группа. Если запрос уже
    присутствует в q, его нельзя второй раз учесть как холодный.
    """
    lookup = {tuple(r[:2]): r[3] for r in audit_rows if r[3]}
    if len(lookup) != np.count_nonzero(audit_rows[:, 3]):
        raise ValueError('Повтор запроса в аудите')
    additional = np.array([lookup.pop(tuple(r[:2]), 0) for r in q], dtype=np.int64)
    n = q[:, 2]
    denominator = n+additional
    values = np.zeros((len(q)+len(lookup), 2))
    values[:len(q), 0] = metrics[:, 0]*IDEAL[n.clip(max=10)]/IDEAL[denominator.clip(max=10)]
    values[:len(q), 1] = metrics[:, 1]*n/denominator
    users = np.r_[q[:, 0], np.array([u for u, i in lookup], dtype=np.int64)]
    return users, values


def summarize(parts, total):
    users = np.concatenate([u for u, _ in parts])
    scores = np.vstack([v for _, v in parts])
    return dict(positive=len(users), users=len(np.unique(users)), queries=total,
                ndcg=float(scores[:, 0].mean()), recall=float(scores[:, 1].mean()),
                ndcg_all=float(scores[:, 0].sum() / total),
                recall_all=float(scores[:, 1].sum() / total))


def compare_final(data, cutoff, *, reserve=False):
    start = time.perf_counter()
    # На двух датах выбора оставляем три четверти покупателей.
    # На последнем дне проверяем всех с теми же параметрами модели.
    days = {1: 1} if reserve else {3: -4, 2: -4}
    paths = prepare(data, {4: 1, **days}, cutoff, listwise=True)
    predict = fit_ensemble(paths[4])
    compile_one('audit_targets')
    run(['./audit_targets.exe', str(cutoff), *map(str, days)])
    name = 'listmle_reserve' if reserve else 'listmle_evaluate'
    report = dict(train_day=4, seeds=SEEDS, epochs=EPOCHS, samples=days,
                  inputs=json.loads((WORK / 'indexed.json').read_text()), dates={})
    observed, extended = [], []
    count = 0
    for day, sample in days.items():
        rows, sizes, q, total = load(paths[day], True)
        values = evaluate(rows, sizes, q, predict(rows['x'].copy()))[:, :2]
        del rows
        all_targets = include_unseen(q, values, audited_targets(day, sample))
        observed.append((q[:, 0], values))
        extended.append(all_targets)
        count += total
        report['dates'][day] = dict(history=summarize(observed[-1:], total),
                                    extended=summarize(extended[-1:], total))
        np.savez(WORK / f'{name}_{day}.npz', q=q, total=total, scores=values,
                 extended_users=all_targets[0], extended_scores=all_targets[1])
    report.update(history=summarize(observed, count), extended=summarize(extended, count))
    report['seconds'] = round(time.perf_counter() - start, 2)
    mem = psutil.Process().memory_info()
    report['peak_mib'] = round(getattr(mem, 'peak_wset', mem.rss) / 2**20, 1)
    (WORK / f'{name}.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(name, report['history'], report['extended'], flush=True)
