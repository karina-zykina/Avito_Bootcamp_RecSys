"""Запуск из корня проекта в Windows с Python 3.12 и g++ в PATH."""
import argparse
import json
import sys
import time
from pathlib import Path

from i2i.answers import select_requests, validate
from i2i.experiment import compare
from i2i.model import RECIPES
from i2i.monitor import run
from i2i.predict import submit
from i2i.runtime import WORK, compile_one, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['evaluate', 'reserve', 'predict', 'validate', 'tests'])
    parser.add_argument('--data', type=Path, default=Path('public_dataset'))
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    if not __debug__:
        parser.error('Запускайте Python без -O для проверки данных')
    config = json.loads(Path('config.json').read_text(encoding='utf8'))
    mode, cutoff = config['experiment'], config['cutoff_us']
    if mode not in RECIPES or type(cutoff) is not int:
        parser.error('Проверьте эксперимент и время среза в config.json')
    WORK.mkdir(exist_ok=True)
    if args.action == 'tests':
        run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'])
        compile_one('tests')
        run(['./tests.exe'])
    elif args.action == 'validate':
        inputs(args.data, cutoff)
        compile_one('engine')
        select_requests(args.data)
        validate(args.data, cutoff, args.output)
    elif args.action == 'predict':
        submit(args.data, mode, args.output, cutoff)
    else:
        compare(args.data, mode, cutoff, reserve=args.action == 'reserve')


if __name__ == '__main__':
    start = time.perf_counter()
    main()
    print('Total seconds', round(time.perf_counter() - start, 2))
