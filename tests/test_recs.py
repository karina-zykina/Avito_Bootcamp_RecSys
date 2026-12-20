import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from i2i.model import RECIPES, columns, matrix
from i2i.slices import DTYPE
from i2i.answers import collect
from i2i.metrics import evaluate


class RecTest(unittest.TestCase):
    def test_metrics_and_ties(self):
        rows = np.zeros(5, dtype=DTYPE)
        rows['id'] = [-5, 1, -8, 7, 4]
        rows['label'] = [0, 1, 1, 0, 0]
        q = np.array([[0, 0, 1], [1, 0, 2], [2, 0, 0]])
        scores = evaluate(rows, [2, 2, 1], q, np.ones(5))
        self.assertAlmostEqual(scores[0, 0], 1 / np.log2(3))
        self.assertAlmostEqual(scores[1, 1], 0.5)
        np.testing.assert_equal(scores[2], np.zeros(4))

    def test_isolated_signals_and_equal_combiner(self):
        x = np.zeros(2, dtype=DTYPE)
        x['x'][:] = np.arange(61)
        for mode in RECIPES:
            np.testing.assert_array_equal(matrix(x, mode)[0], columns(mode))
            self.assertEqual(columns(mode)[:41], list(range(41)))
        channels = [columns(name)[41:] for name in ('item', 'user', 'contacts', 'geo', 'repeat')]
        self.assertEqual(sum(channels, []), list(range(41, 61)))
        self.assertEqual(columns('fusion'), columns('expand'))

    def test_reassemble_main(self):
        with tempfile.TemporaryDirectory() as root, patch('i2i.answers.WORK', Path(root)):
            path = Path(root)
            (path / 'unknown.txt').write_text('2\n')
            part = path / 'part.txt'
            part.write_text('1 42 -27\n0 -2147483648\n')
            requests = ['first', 'second', 'empty']
            collect(requests, [-1, 0, 2, 1], [part], path)
            with (path / 'answer.csv').open() as f:
                self.assertEqual(list(csv.reader(f)), [['request_id', 'item_ids'],
                    ['first', '-2147483648'], ['second', '42 -27'], ['empty', '']])
            with self.assertRaises(ValueError):
                collect(requests, [-1, 0, 2, 1], [part, part], path)
