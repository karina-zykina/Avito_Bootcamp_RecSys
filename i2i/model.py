"""Названия столбцов соответствуют порядку записи в cpp/recs.cpp."""
import lightgbm as lgb
import numpy as np

from .slices import load

PARAMS = dict(objective='lambdarank', metric='ndcg', eval_at=[10], learning_rate=.055,
              num_leaves=15, min_data_in_leaf=90, lambda_l2=3., max_bin=63,
              num_threads=4, deterministic=True, force_col_wise=True, seed=42, verbosity=-1)
NAMES = ('score position popularity inv_pop same_location age idle contact_rate fav_rate '
         'views favs sessions recency last_view last_fav inv_history after_anchor anchor_age history_size '
         'inv_anchor similarity inv_other rrf max_sim inv_local group_size').split()
NAMES += [f'{event}_{field}' for event in ('view', 'fav', 'msg')
          for field in ('users', 'week', 'day', 'edge24', 'edge1')]


def export(model, path, feature_indices=None):
    with open(path, 'w') as out:
        for tree in model.dump_model()['tree_info']:
            rows = []

            def visit(node):
                i = len(rows)
                rows.append(None)
                if 'leaf_value' in node:
                    rows[i] = (-1, 0, 0, node['leaf_value'])
                else:
                    assert node['decision_type'] == '<=' and node['missing_type'] != 'Zero'
                    feature = node['split_feature']
                    if feature_indices is not None:
                        feature = feature_indices[feature]
                    rows[i] = (feature, visit(node['left_child']),
                               visit(node['right_child']), node['threshold'])
                return i

            visit(tree['tree_structure'])
            print(len(rows), file=out)
            for row in rows:
                print(*row, file=out)


FIELDS = [
    'item_cos', 'item_mass', 'item_best', 'item_support',
    'user_affinity', 'user_contacts', 'user_favs', 'user_common',
    'contact_sim', 'contact_weight', 'contact_forward', 'contact_count',
    'location_view', 'location_fav', 'location_msg', 'location_lift',
    'repeat_share', 'session_proximity', 'repeat_gap', 'views_after_fav',
]
RECIPES = {
    'control': (),  # 01. Базовый ранжировщик.
    'item': (0,),  # 02. Совместные действия вокруг восьми ключей.
    'user': (1,),  # 03. Продолжения интереса у похожих покупателей.
    'contacts': (2,),  # 04. Соседи по первым сообщениям по общим объявлениям.
    'geo': (3,),  # 05. Профиль локаций по трем типам действий.
    'repeat': (4,),  # 06. Повторный интерес и близость к якорю в сессии.
    'fusion': (0, 1, 2, 3, 4),  # 07. Совместное использование пяти рекомендательных сигналов.
    'expand': (0, 1, 2, 3, 4),  # 08. Пересборка сотни с коллаборативными соседями.
}


def columns(mode):
    return list(range(41)) + [41+4*j+i for j in RECIPES[mode] for i in range(4)]


def matrix(rows, mode):
    return np.ascontiguousarray(rows['x'][:, columns(mode)])


def fit(path, mode):
    rows, sizes, q, _ = load(path, mode == 'expand')
    keep = np.add.reduceat(rows['label'], np.cumsum(sizes)-sizes) > 0
    chosen = rows[np.repeat(keep, sizes)]
    del rows
    names = [(NAMES+FIELDS)[i] for i in columns(mode)]
    model = train_ranker(matrix(chosen, mode), chosen['label'].copy(), sizes[keep], names=names)
    stats = dict(pairs=len(chosen), queries=len(sizes[keep]), users=len(np.unique(q[keep, 0])))
    return model, stats


def train_ranker(x, y, sizes, weights=None, names=NAMES, params=PARAMS):
    if sum(sizes) != len(y) or len(x) != len(y):
        raise ValueError('Границы групп не совпадают с числом кандидатов')
    dataset = lgb.Dataset(x, label=y, group=sizes, weight=weights, feature_name=names)
    return lgb.train(params, dataset, num_boost_round=65)
