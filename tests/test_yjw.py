"""Checks on the real downloaded tables. Run after `python src/yjw.py fetch`."""
import csv, gzip, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np, yjw as Y


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.src, c.geo, c.S = Y.load(); c.X, c.y = Y.features(c.S), Y.jump(c.S)

    def test_jump_matches_a_plain_recount(self):
        with gzip.open(Y.DATA / "eurostat.csv.gz", "rt") as f:
            v = {(r["geo"], Y.parse(r["month"])): float(r["value"]) for r in csv.DictReader(f) if r["series"] == "youth"}
        n = 0
        for i, g in enumerate(self.geo):
            for t in range(Y.mnum(2006, 1), Y.mnum(2025, 9), 7):
                a, b = [v.get((g, t - k)) for k in range(6)], [v.get((g, t + 12 - k)) for k in range(6)]
                got = self.y[i, t - Y.START]
                if None in a or None in b: self.assertTrue(np.isnan(got)); continue
                self.assertEqual(bool(got), round(sum(b) / 6 - sum(a) / 6, 9) >= 2, (g, Y.label(t))); n += 1
        self.assertGreater(n, 800)

    def test_no_look_ahead(self):
        for t in (Y.mnum(2009, 3), Y.mnum(2019, 8)):
            k = t - Y.START + 1; early = {s: a[:, :k] for s, a in self.S.items()}
            np.testing.assert_allclose(Y.features(early)[:, -1], self.X[:, k - 1])

    def test_training_outcomes_were_known(self):
        """Changing everything from January 2015 on must not change any forecast made for 2014 or January 2015."""
        cut = Y.mnum(2015, 1) - Y.START; y2 = self.y.copy(); y2[:, cut - 12:] = 1 - y2[:, cut - 12:]
        a, b = Y.backtest(self.X, self.y, draws=0)[1], Y.backtest(self.X, y2, draws=0)[1]
        q = a[:, 1] <= Y.mnum(2015, 1); np.testing.assert_allclose(a[q][:, 3:], b[q][:, 3:])

    def test_auc_by_counting_pairs(self):
        R = Y.backtest(self.X, self.y, draws=0)[1]; p, o = R[:, 3], R[:, 2]; a, b = p[o == 1][:, None], p[o == 0][None]
        self.assertAlmostEqual(Y.auc(o, p), ((a > b) + .5 * (a == b)).mean(), places=10)


if __name__ == "__main__": unittest.main()
