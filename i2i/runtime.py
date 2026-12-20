"""Сборка C++ и подготовка общего индекса по микрокатегории и региону."""
import json
import subprocess
import time
from pathlib import Path

import psutil

from .prepare import fingerprint, prepare

DAY = 86_400_000_000
WORK = Path('work')


def run(cmd):
    start = time.perf_counter()
    print(' '.join(cmd), flush=True)
    with subprocess.Popen(cmd) as child:
        proc = psutil.Process(child.pid)
        peak = 0
        while child.poll() is None:
            try:
                peak = max(peak, proc.memory_info().rss)
            except psutil.NoSuchProcess:
                break
            time.sleep(.1)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, cmd)
    record = dict(cmd=cmd, seconds=round(time.perf_counter()-start, 3), peak_MiB=round(peak/2**20, 1))
    with (WORK / 'runs.jsonl').open('a') as f:
        print(json.dumps(record), file=f)
    print(record, flush=True)
    return record


def compile_one(name):
    exe = Path(name + '.exe')
    source = Path('cpp') / (name + '.cpp')
    deps = [source, *Path('cpp').glob('*.h')]
    if not exe.exists() or any(p.stat().st_mtime_ns > exe.stat().st_mtime_ns for p in deps):
        run(['g++', '-std=c++20', '-O3', str(source), '-o', str(exe)])


def inputs(data, cutoff):
    indexed = WORK / 'indexed.json'
    key = fingerprint(data, cutoff)
    if indexed.exists() and json.loads(indexed.read_text()) == key:
        return
    indexed.unlink(missing_ok=True)
    prepare(data, cutoff, WORK)
    compile_one('audit')
    compile_one('index')
    run(['./audit.exe', str(cutoff)])
    run(['./index.exe'])
    indexed.write_text(json.dumps(key, indent=2))
