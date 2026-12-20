"""Запуск из корня проекта в Windows с Python 3.12 и g++ в PATH."""
import argparse
import json
import sys
import time
from pathlib import Path

from i2i.answers import select_requests, validate
from i2i.experiment import compare
from i2i.monitor import run
from i2i.predict import submit, submit_listmle
from i2i.runtime import WORK, compile_one, inputs

# Номера совпадают с оглавлением EXPERIMENTS.md и названиями веток.
EXPERIMENTS = {
    '01': 'control', '02': 'item', '03': 'user', '04': 'contacts', '05': 'geo',
    '06': 'repeat', '07': 'fusion', '08': 'expand', '09': 'listmle',
}


def experiment_id(value):
    key = str(value).zfill(2)
    if key in EXPERIMENTS:
        return key
    for number, name in EXPERIMENTS.items():
        if name == value:
            return number
    raise argparse.ArgumentTypeError('Выберите номер эксперимента от 01 до 09')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['evaluate', 'reserve', 'predict', 'validate', 'tests'])
    parser.add_argument('--data', type=Path, default=Path('public_dataset'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--experiment', type=experiment_id, choices=list(EXPERIMENTS))
    args = parser.parse_args()
    if not __debug__:
        parser.error('Запускайте Python без -O для проверки данных')
    config = json.loads(Path('config.json').read_text(encoding='utf8'))
    try:
        number = args.experiment or experiment_id(config['experiment'])
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    mode, cutoff = EXPERIMENTS[number], config['cutoff_us']
    if args.output is None:
        args.output = Path('predictions') / f'experiment-{number}'
    if type(cutoff) is not int:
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
    elif mode == 'listmle':
        if args.action == 'predict':
            submit_listmle(args.data, args.output, cutoff)
        else:
            from i2i.listwise_eval import compare_final
            compare_final(args.data, cutoff, reserve=args.action == 'reserve')
    elif args.action == 'predict':
        submit(args.data, mode, args.output, cutoff)
    else:
        compare(args.data, mode, cutoff, reserve=args.action == 'reserve')


if __name__ == '__main__':
    start = time.perf_counter()
    main()
    print('Total seconds', round(time.perf_counter() - start, 2))
