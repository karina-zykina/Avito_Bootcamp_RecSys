"""Сборка C++ и подготовка общего индекса по микрокатегории и региону."""
from pathlib import Path

from .monitor import run
from .prepare import prepare, request_source

DAY = 86_400_000_000
WORK = Path('work')


def compile_one(name):
    exe = Path('serve.exe' if name == 'engine' else name + '.exe')
    source = Path('cpp') / (name + '.cpp')
    deps = [source, *Path('cpp').glob('*.h')]
    if not exe.exists() or any(p.stat().st_mtime_ns > exe.stat().st_mtime_ns for p in deps):
        run(['g++', '-std=c++20', '-O3', str(source), '-o', str(exe)])


def inputs(data, cutoff):
    manifest = WORK/'manifest.json'
    indexed = WORK/'indexed.json'
    if not indexed.exists():
        manifest.unlink(missing_ok=True)
    prepare(data, cutoff)
    key = manifest.read_bytes()
    if indexed.exists() and indexed.read_bytes() == key:
        return
    indexed.unlink(missing_ok=True)
    import pyarrow.parquet as pq
    source = request_source(data)
    df = pq.read_table(source).to_pandas()
    if source.name == 'requests_extra.parquet':
        small = pq.read_table(data / 'requests.parquet').to_pandas().set_index('request_id')
        assert df.set_index('request_id').loc[small.index].equals(small)
    df[['anchor_view_offset_us','user_id','anchor_item_id']].to_records(index=False).tofile(WORK/'queries.bin')
    del df
    compile_one('audit')
    compile_one('index')
    run(['./audit.exe', str(cutoff)])
    run(['./index.exe'])
    indexed.write_bytes(key)
