"""Оценка на полном множестве целей и парный бутстрэп по покупателям."""
import json
import time

import numpy as np
import psutil

from .model import PARAMS
from .runtime import WORK

GAIN = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0., GAIN.cumsum()]


def dcg_ratio(found, target):
    return IDEAL[min(10,found)]/IDEAL[min(10,target)] if target else 0.


def evaluate(rows, sizes, q, prediction):
    assert len(prediction)==len(rows) and np.isfinite(prediction).all()
    scores = []
    start = 0
    for size, target in zip(sizes, q[:,2]):
        part = slice(start,start+size)
        order = np.lexsort((rows['id'][part], -prediction[part]))
        label = rows['label'][part]
        found = int(label.sum())
        assert found <= target
        hits = label[order[:10]]
        ndcg = hits @ GAIN[:len(hits)] / IDEAL[min(10,target)] if target else 0.
        scores.append((ndcg, label[:100].sum()/target, found/target, dcg_ratio(found,target))
                      if target else (0., 0., 0., 0.))
        start += size
    return np.array(scores)


def interval(uid, diff):
    _, group = np.unique(uid, return_inverse=True)
    total = np.bincount(group, weights=diff)
    count = np.bincount(group)
    draws = np.random.default_rng(42).integers(len(total), size=(1000, len(total)))
    return np.quantile(total[draws].sum(1)/count[draws].sum(1), [.025, .975])


def evaluate_split(rows, sizes, queries, total, scores):
    """Метки и знаменатели берутся из полного множества допустимых целей."""
    metrics = evaluate(rows, sizes, queries, scores)
    seen = fresh = 0
    offset = 0
    for size in sizes:
        part = slice(offset, offset + size)
        order = np.lexsort((rows['id'][part], -scores[part]))[:10]
        hits = rows[part][order]
        # Просмотр или избранное до среза. Нулевой ранг также бывает вне источника.
        known = (hits['x'][:, 9] > 0) | (hits['x'][:, 10] > 0)
        seen += int(hits['label'][known].sum())
        fresh += int(hits['label'][~known].sum())
        offset += size
    target_seen = int(queries[:, 3].sum())
    target_new = int(queries[:, 2].sum()) - target_seen
    stats = dict(
        queries=total, positive=len(queries), users=len(np.unique(queries[:, 0])),
        pairs=len(rows), full_10=int((sizes >= 10).sum()), full_100=int((sizes >= 100).sum()),
        hit_queries=int((metrics[:, 2] > 0).sum()),
        seen_hits=seen, new_hits=fresh, seen_targets=target_seen, new_targets=target_new,
        ndcg=float(metrics[:, 0].mean()), recall=float(metrics[:, 1].mean()),
        pool_recall=float(metrics[:, 2].mean()), oracle=float(metrics[:, 3].mean()),
        ndcg_all=float(metrics[:, 0].sum() / total), recall_all=float(metrics[:, 1].sum() / total),
    )
    return queries, metrics, stats


def paired(users, delta):
    return dict(delta=float(delta.mean()), ci95=interval(users, delta).tolist())


def report_run(name, config, splits, start, reference=None, params=PARAMS):
    """Сохраняем пары, а в отчет передаем только агрегаты без идентификаторов."""
    dest = WORK / name
    report = dict(name=name, config=config, inputs=json.loads((WORK / 'indexed.json').read_text()),
                  results={}, learner=params, iterations=65 if params else 0, bootstrap=1000)
    for day, (queries, metrics, stats) in splits.items():
        np.savez(WORK / f'{name}_{day}.npz', q=queries, scores=metrics, total=stats['queries'])
    # Покупатель, попавший в обе даты, при бутстрэпе переносится целиком.
    for day in [*splits, 'pooled']:
        days = list(splits) if day == 'pooled' else [day]
        metrics = np.concatenate([splits[d][1] for d in days])
        users = np.concatenate([splits[d][0][:, 0] for d in days])
        total = sum(splits[d][2]['queries'] for d in days)
        stats = dict(splits[day][2]) if day != 'pooled' else dict(
            queries=total, positive=len(users), users=len(np.unique(users)),
            ndcg=float(metrics[:, 0].mean()), recall=float(metrics[:, 1].mean()),
            pool_recall=float(metrics[:, 2].mean()), oracle=float(metrics[:, 3].mean()),
            ndcg_all=float(metrics[:, 0].sum() / total), recall_all=float(metrics[:, 1].sum() / total),
        )
        if reference:
            baseline = []
            for d in days:
                q, values, control = reference[d]
                # У разных графов может меняться наличие соседей якоря (поле 5).
                fields = [0, 1, 2, 3, 4, 6]
                np.testing.assert_array_equal(q[:, fields], splits[d][0][:, fields])
                if control['queries'] != splits[d][2]['queries']:
                    raise ValueError('Число запросов в контроле изменилось')
                baseline.append(values)
            delta = metrics - np.concatenate(baseline)
            stats['ndcg_diff'] = paired(users, delta[:, 0])
            stats['recall_diff'] = paired(users, delta[:, 1])
        report['results'][str(day)] = stats
        print(name, day, json.dumps(stats), flush=True)
    report['seconds'] = round(time.perf_counter() - start, 3)
    memory = psutil.Process().memory_info()
    report['peak_mib'] = round(getattr(memory, 'peak_wset', memory.rss) / 2**20, 1)
    dest.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(name, report['seconds'], 'seconds', report['peak_mib'], 'MiB', flush=True)
