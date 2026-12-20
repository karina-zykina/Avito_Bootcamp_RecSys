"""Названия столбцов соответствуют порядку записи в cpp/recs.cpp."""
import numpy as np

from .slices import training_rows

PARAMS = dict(objective='lambdarank', metric='ndcg', eval_at=[10], learning_rate=.055,
              num_leaves=15, min_data_in_leaf=90, lambda_l2=3., max_bin=63,
              num_threads=4, deterministic=True, force_col_wise=True, seed=42, verbosity=-1)
NAMES = ('score position popularity inv_pop same_location age idle contact_rate fav_rate '
         'views favs sessions recency last_view last_fav inv_history after_anchor anchor_age history_size '
         'inv_anchor similarity inv_other rrf max_sim inv_local group_size').split()
NAMES += [f'{event}_{field}' for event in ('view', 'fav', 'msg')
          for field in ('users', 'week', 'day', 'edge24', 'edge1')]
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


def fit(path, mode):
    import lightgbm as lgb

    rows, sizes, users = training_rows(path, mode == 'expand')
    indices = columns(mode)
    names = [(NAMES + FIELDS)[i] for i in indices]

    def matrix(x):
        return np.ascontiguousarray(x[:, indices])

    dataset = lgb.Dataset(matrix(rows['x']), label=rows['label'].copy(),
                          group=sizes, feature_name=names)
    model = lgb.train(PARAMS, dataset, num_boost_round=65)

    def predict(x):
        return model.predict(matrix(x), num_threads=PARAMS['num_threads'])

    return predict, dict(pairs=len(rows), queries=len(sizes), users=len(np.unique(users)))
