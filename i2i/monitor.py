import json
import subprocess
import time
from pathlib import Path

import psutil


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
    with Path('work/runs.jsonl').open('a') as f:
        print(json.dumps(record), file=f)
    print(record, flush=True)
    return record
