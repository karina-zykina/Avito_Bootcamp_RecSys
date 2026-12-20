"""Пакетная конвертация Parquet в локальные разделы по группе допуска."""
import hashlib
import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

FILES = ['catalog', 'history', 'requests']
META = ['microcat_id', 'region_id', 'location_id']
REQUEST = ['request_id', 'user_id', 'anchor_item_id', 'anchor_view_offset_us']
FIELDS = [['item_id', *META], ['user_id', 'item_id', 'event_type', 'event_time_offset_us', *META], REQUEST]
NA = -2147483648
EVENTS = ['view', 'favorite', 'first_text_message']


def fingerprint(data, cutoff):
    hashes = {}
    for name in FILES:
        path = data / f'{name}.parquet'
        with path.open('rb') as source:
            hashes[name] = hashlib.file_digest(source, 'sha256').hexdigest()
    return {'version': 1, 'T': cutoff, 'inputs': hashes}


def prepare(data, cutoff, work):
    work.mkdir(exist_ok=True)
    start = time.perf_counter()
    audit = {}
    for idx, (name, cols) in enumerate(zip(FILES, FIELDS)):
        p = pq.ParquetFile(data / (name + '.parquet'))
        schema = p.schema_arrow
        print(name, p.metadata.num_rows, schema, flush=True)
        for col in cols:
            typ = schema.field(col).type
            if col in ('event_type', 'request_id'):
                assert typ in (pa.string(), pa.large_string())
            else:
                assert typ == (pa.int64() if col.endswith('_us') else pa.int32())
        if name == 'requests':
            q = p.read(columns=cols)
            assert all(col.null_count == 0 for col in q.columns)
            assert pc.count_distinct(q['request_id']).as_py() == len(q)
            times = q['anchor_view_offset_us'].to_numpy()
            assert times.max() <= cutoff
            audit[name] = dict(rows=len(q), users=pc.count_distinct(q['user_id']).as_py(),
                               times=[int(times.min()), int(times.max())])
            # Порядок полей соответствует структуре Query в cpp/common.h.
            fields = [times, q['user_id'].to_numpy(), q['anchor_item_id'].to_numpy()]
            np.rec.fromarrays(fields).tofile(work / 'queries.bin')
            continue
        handles = [(work / f'{name}{j}.bin').open('wb') for j in range(128)]
        stat = audit[name] = dict(rows=p.metadata.num_rows, null_region=0, events=[0]*3)
        for batch in p.iter_batches(262144, columns=cols):
            a = {}
            for c in cols:
                x = batch.column(c)
                if c == 'region_id':
                    assert not pc.any(pc.equal(x, NA)).as_py()
                    stat['null_region'] += x.null_count
                    x = x.fill_null(NA)
                if c == 'event_type':
                    x = pc.index_in(x, value_set=pa.array(EVENTS, type=x.type))
                    assert x.null_count == 0
                    stat['events'] = (np.bincount(x.to_numpy(), minlength=3) + stat['events']).tolist()
                assert x.null_count == 0
                a[c] = x.to_numpy()
            if idx:
                t = a['event_time_offset_us']
                stat['min'] = int(min(t.min(), stat.get('min', t.min())))
                stat['max'] = int(max(t.max(), stat.get('max', t.max())))
                # Два слова сохраняют все 64 бита смещения, включая знак.
                values = [t.astype('i4'), (t >> 32).astype('i4'), a['user_id'], a['item_id'],
                          *[a[c] for c in META], a['event_type']]
            else:
                values = [a[c] for c in cols]
            g = (a['microcat_id'] * 31 + a['region_id']) & 127
            order = np.argsort(g.astype('u1'), kind='stable')
            buf = np.column_stack(values)[order]
            assert buf.dtype == np.int32
            off = 0
            for out, size in zip(handles, np.bincount(g, minlength=128)):
                out.write(buf[off:off+size].tobytes())
                off += size
        for out in handles:
            out.close()
        print(stat, time.perf_counter()-start, flush=True)
    (work / 'audit.json').write_text(json.dumps(audit, indent=2))
