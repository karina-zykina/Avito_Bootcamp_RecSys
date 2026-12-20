"""Оценка на полном множестве целей и парный бутстрэп по покупателям."""
import json
import time

import numpy as np
import psutil

from .model import PARAMS
from .runtime import WORK

GAIN = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0., GAIN.cumsum()]


def evaluate(rows, sizes, q, prediction):
    """В знаменателе остаются все цели, в том числе за пределами сотни."""
    assert len(prediction) == len(rows) and np.isfinite(prediction).all()
    scores = np.zeros((len(q), 2))
    seen = fresh = start = 0
    for j, (size, target) in enumerate(zip(sizes, q[:, 2], strict=True)):
        part = slice(start, start + size)
        order = np.lexsort((rows['id'][part], -prediction[part]))[:10]
        top = rows[part][order]
        found = int(rows['label'][part].sum())
        assert 0 < target and found <= target and size <= 100
        scores[j, 0] = top['label'] @ GAIN[:len(top)] / IDEAL[min(10, target)]
        scores[j, 1] = found / target
        # Просмотр или избранное до среза.
        known = (top['x'][:, 9] > 0) | (top['x'][:, 10] > 0)
        seen += int(top['label'][known].sum())
        fresh += int(top['label'][~known].sum())
        start += size
    return scores, seen, fresh


def interval(uid, diff):
    _, group = np.unique(uid, return_inverse=True)
    total = np.bincount(group, weights=diff)
    count = np.bincount(group)
    draws = np.random.default_rng(42).integers(len(total), size=(1000, len(total)))
    return np.quantile(total[draws].sum(1)/count[draws].sum(1), [.025, .975])


def evaluate_split(rows, sizes, queries, total, scores):
    """Метки и знаменатели берутся из полного множества допустимых целей."""
    metrics, seen, fresh = evaluate(rows, sizes, queries, scores)
    target_seen = int(queries[:, 3].sum())
    target_new = int(queries[:, 2].sum()) - target_seen
    stats = dict(
        queries=total, positive=len(queries), users=len(np.unique(queries[:, 0])),
        pairs=len(rows), full_10=int((sizes >= 10).sum()), full_100=int((sizes >= 100).sum()),
        hit_queries=int((metrics[:, 1] > 0).sum()),
        seen_hits=seen, new_hits=fresh, seen_targets=target_seen, new_targets=target_new,
        ndcg=float(metrics[:, 0].mean()), recall=float(metrics[:, 1].mean()),
        ndcg_all=float(metrics[:, 0].sum() / total), recall_all=float(metrics[:, 1].sum() / total),
    )
    return queries, metrics, stats


def paired(users, delta):
    return dict(delta=float(delta.mean()), ci95=interval(users, delta).tolist())


def report_run(name, config, splits, start, reference):
    """В отчет входят только агрегаты без идентификаторов."""
    dest = WORK / name
    report = dict(name=name, config=config, inputs=json.loads((WORK / 'indexed.json').read_text()),
                  results={}, learner=PARAMS, iterations=65, bootstrap=1000)
    for day, (q, _, control) in reference.items():
        np.testing.assert_array_equal(q, splits[day][0])
        if control['queries'] != splits[day][2]['queries']:
            raise ValueError('Число запросов в контроле изменилось')
    # Покупатель, попавший в обе даты, при бутстрэпе переносится целиком.
    for day in [*splits, 'pooled']:
        days = list(splits) if day == 'pooled' else [day]
        metrics = np.concatenate([splits[d][1] for d in days])
        users = np.concatenate([splits[d][0][:, 0] for d in days])
        total = sum(splits[d][2]['queries'] for d in days)
        stats = dict(splits[day][2]) if day != 'pooled' else dict(
            queries=total, positive=len(users), users=len(np.unique(users)),
            ndcg=float(metrics[:, 0].mean()), recall=float(metrics[:, 1].mean()),
            ndcg_all=float(metrics[:, 0].sum() / total), recall_all=float(metrics[:, 1].sum() / total),
        )
        baseline = np.concatenate([reference[d][1] for d in days])
        stats['control'] = dict(ndcg=float(baseline[:, 0].mean()), recall=float(baseline[:, 1].mean()))
        for field in ('hit_queries', 'seen_hits', 'new_hits', 'seen_targets', 'new_targets'):
            stats[field] = sum(splits[d][2][field] for d in days)
            stats['control'][field] = sum(reference[d][2][field] for d in days)
        delta = metrics - baseline
        stats['ndcg_diff'] = paired(users, delta[:, 0])
        stats['recall_diff'] = paired(users, delta[:, 1])
        report['results'][str(day)] = stats
        print(name, day, json.dumps(stats), flush=True)
    report['seconds'] = round(time.perf_counter() - start, 3)
    memory = psutil.Process().memory_info()
    report['peak_mib'] = round(getattr(memory, 'peak_wset', memory.rss) / 2**20, 1)
    dest.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(name, report['seconds'], 'seconds', report['peak_mib'], 'MiB', flush=True)
