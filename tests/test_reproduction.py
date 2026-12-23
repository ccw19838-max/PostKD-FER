"""Lightweight tests. No downloads, private data, PyTorch or GPU required."""
import contextlib
import io
import unittest

from tools.evaluate_ferplus import VOTES, majority
from tools.verify_results import main, scores


class ReproductionTests(unittest.TestCase):
    def votes(self, **values):
        return majority({v: values.get(v, 0) for v in VOTES})

    def test_singletons_before_majority(self):
        self.assertEqual(self.votes(fear=4, anger=3, neutral=1, disgust=1, nf=1), 1)
        self.assertIsNone(self.votes(anger=1))
        self.assertEqual(self.votes(happiness=6, sadness=4), 3)

    def test_ambiguous_or_excluded_winner(self):
        self.assertIsNone(self.votes(anger=4, disgust=4))
        self.assertIsNone(self.votes(anger=4, disgust=2, unknown=2))
        self.assertIsNone(self.votes(contempt=6, fear=4))
        self.assertIsNone(self.votes(nf=8, neutral=2))
        self.assertIsNone(self.votes(unknown=7, anger=3))

    def test_class_mapping(self):
        for i, name in enumerate(('surprise', 'fear', 'disgust', 'happiness',
                                  'sadness', 'anger', 'neutral')):
            self.assertEqual(self.votes(**{name: 10}), i)

    def test_invalid_votes(self):
        with self.assertRaises(ValueError):
            self.votes(fear=-1)

    def test_perfect_classifier(self):
        result = scores([[int(i == j) for j in range(7)] for i in range(7)])
        for metric in ('accuracy', 'mean_class_accuracy', 'macro_f1'):
            self.assertEqual(result[metric], 100)

    def test_reference_tables(self):
        with contextlib.redirect_stdout(io.StringIO()):
            main()
