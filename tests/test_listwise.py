import tempfile
import unittest
from pathlib import Path

import numpy as np

from train import EXPERIMENTS, experiment_id
from i2i.model import RECIPES
from i2i.listwise import train
from i2i.listwise_eval import include_unseen
from i2i.predict import CANDIDATE, rank_part


class ListwiseTest(unittest.TestCase):
    def test_experiment_numbers(self):
        self.assertEqual(list(EXPERIMENTS), [f'{i:02}' for i in range(1, 10)])
        self.assertEqual(list(EXPERIMENTS.values()), [*RECIPES, 'listmle'])
        for number, name in EXPERIMENTS.items():
            self.assertEqual(experiment_id(name), number)
            self.assertEqual(experiment_id(int(number)), number)

    def test_short_and_empty_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / 'pool'
            part.with_suffix('.txt').write_text('2 3\n0 0\n1 1\n')
            rows = np.zeros(4, dtype=CANDIDATE)
            rows['id'] = [2, -7, 4, -21]
            rows['x'][:, 0] = [1., 1., 2., -5.]
            rows.tofile(part.with_suffix('.bin'))
            result = rank_part(part, lambda x: x[:, 0])
            self.assertEqual(result.read_text().splitlines(), ['2 4 -7 2', '0', '1 -21'])
            rows[:3].tofile(part.with_suffix('.bin'))
            with self.assertRaises(ValueError):
                rank_part(part, lambda x: x[:, 0])

    def test_unseen_targets(self):
        q = np.array([[-12, -9, 1], [6, 8, 2]])
        values = np.array([[1., 1.], [0., .5]])
        extra = np.array([[6, 8, 2, 0], [-12, -9, 0, 1], [6, 9, 0, 3]])
        users, scores = include_unseen(q, values, extra)
        np.testing.assert_array_equal(users, [-12, 6, 6])
        np.testing.assert_allclose(scores, [[1/(1+1/np.log2(3)), .5], [0., .5], [0., 0.]])
        np.testing.assert_allclose(values, [[1., 1.], [0., .5]])

    def test_padding_and_seed(self):
        x = np.arange(6*61, dtype=np.float32).reshape(6, 61)
        sizes = np.array([2, 4])
        y = np.array([1, 0, 0, 1, 1, 0])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'model'
            first, _ = train(x, y, sizes, dest, epochs=1)
            second, _ = train(x, y, sizes, dest, epochs=1)
            self.assertTrue(np.isfinite(first(x)).all())
            np.testing.assert_array_equal(first(x), second(x))
            with self.assertRaises(ValueError):
                train(x, np.zeros_like(y), sizes, dest, epochs=1)


if __name__ == '__main__':
    unittest.main()
