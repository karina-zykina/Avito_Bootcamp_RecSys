"""Небольшой набор Parquet для проверки пайплайна без архива задания."""
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def make_data(path):
    path = Path(path)
    path.mkdir(exist_ok=True, parents=True)
    hour = 3_600_000_000
    meta = {i: (5, i % 4, 7) for i in range(-64, 65) if i}
    meta.update({i: (5, 0, 8) for i in (101, 102, 103)})
    events, requests = [], []
    for j in range(64):
        user = j - 32 if j < 32 else j - 31
        # На каждом срезе выборки 1/16 и 3/4 содержат покупателей с целями.
        for day in (18, 17, 16, 11, 10, 9, 4, 3, 2, 1, 0):
            t = -24 * day * hour
            item = 1 + (j + day) % 64
            anchor = -item
            events.append((user, item, 'view', t - 3 * hour, *meta[item]))
            if j % 3 == 0:
                events.append((user, item, 'favorite', t - 2 * hour, *meta[item]))
            events.append((user, anchor, 'view', t - hour, *meta[anchor]))
            if day:
                # У части покупателей цель уже была в истории просмотров.
                target = item if j % 2 == 0 else 1 + (item + 30) % 64
                events.append((user, target, 'first_text_message', t + hour, *meta[target]))
            else:
                requests.append((f'q{j}', user, anchor, t - hour))

    # В соседнем регионе после исключения якоря останутся только два товара.
    events.append((1, 101, 'view', -hour, *meta[101]))
    requests.append(('short', 1, 101, -hour))
    fields = ['microcat_id', 'location_id', 'region_id']

    def save(name, columns, rows):
        schema = pa.schema([(key, pa.string() if key in ('request_id', 'event_type')
                              else pa.int64() if key.endswith('_us') else pa.int32())
                             for key in columns])
        table = pa.Table.from_arrays(list(zip(*rows, strict=True)), schema=schema)
        pq.write_table(table, path / f'{name}.parquet')

    save('catalog', ['item_id', *fields], [(i, *g) for i, g in meta.items()])
    save('history', ['user_id', 'item_id', 'event_type', 'event_time_offset_us', *fields], events)
    save('requests', ['request_id', 'user_id', 'anchor_item_id', 'anchor_view_offset_us'], requests)


if __name__ == '__main__':
    make_data('work/sample')
