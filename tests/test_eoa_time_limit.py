"""Wall-clock budgets for the evolutionary search.

Covers the P0 runtime-budget work: an EOA run must stop at a deadline instead of
running every generation its configuration allows, must say *why* it stopped,
and must forward an AML-level ``time_limit`` to the search.
"""

import time
import unittest
from collections import OrderedDict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from SKSurrogate.aml import AML
from SKSurrogate.eoa import (
    AnyTermination,
    EOA,
    MaxGenTermination,
    TimeLimitTermination,
)
from SKSurrogate.structsearch import Integer, Real


class _SlowFitness:
    """Fitness that burns ``delay`` seconds per individual and records calls."""

    def __init__(self, delay):
        self.delay = delay
        self.calls = 0

    def __call__(self, individuals):
        scored = OrderedDict()
        for genes in individuals:
            time.sleep(self.delay)
            self.calls += 1
            scored[genes] = 1.0
        return scored


class TimeLimitTerminationTests(unittest.TestCase):
    def test_clock_starts_on_first_call_so_the_first_generation_always_runs(self):
        ticks = iter([100.0, 100.0, 105.0])
        termination = TimeLimitTermination(time_limit=4.0, clock=lambda: next(ticks))

        self.assertFalse(termination(None))  # starts the clock, never stops here
        self.assertFalse(termination(None))  # 0 s elapsed
        self.assertTrue(termination(None))  # 5 s elapsed, budget 4 s

    def test_none_never_fires(self):
        termination = TimeLimitTermination(time_limit=None)
        self.assertFalse(termination(None))
        self.assertFalse(termination(None))

    def test_any_termination_reports_the_operator_that_fired(self):
        from types import SimpleNamespace

        class Always:
            reason = "always"

            def __call__(self, ref):
                return True

        always = Always()
        combined = AnyTermination(MaxGenTermination(), always)
        ref = SimpleNamespace(generation_num=0, max_generations=10)

        self.assertTrue(combined(ref))
        self.assertEqual(combined.reason(ref), "always")


class EOAWallClockTests(unittest.TestCase):
    def test_run_stops_at_the_deadline_and_says_so(self):
        fitness = _SlowFitness(delay=0.05)
        started = time.monotonic()
        eoa = EOA(
            population=[("a",), ("b",), ("c",)],
            fitness=fitness,
            num_parents=2,
            max_generations=50,
            time_limit=0.3,
            random_state=0,
        )
        eoa()

        elapsed = time.monotonic() - started
        self.assertEqual(eoa.termination_reason, "time_limit")
        self.assertLess(eoa.generation_num, 50)
        # The deadline is checked between generations, so the overshoot is bounded
        # by roughly one generation (two fitness sweeps of two individuals).
        self.assertLess(elapsed, 5.0)
        self.assertGreater(eoa.generation_num, 0)

    def test_generation_cap_still_wins_without_a_time_limit(self):
        fitness = _SlowFitness(delay=0.0)
        eoa = EOA(
            population=[("a",), ("b",), ("c",)],
            fitness=fitness,
            num_parents=2,
            max_generations=1,
            random_state=0,
        )
        eoa()

        self.assertEqual(eoa.termination_reason, "max_generations")
        self.assertEqual(eoa.generation_num, 1)

    def test_aml_forwards_the_time_limit_to_the_evolutionary_run(self):
        X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=float)
        y = np.array([0, 1, 0, 1, 0, 1], dtype=int)
        automl = AML(
            config={
                "sklearn.linear_model.LogisticRegression": {"C": Real(0.1, 1.0)},
                "sklearn.tree.DecisionTreeClassifier": {"max_depth": Integer(1, 3)},
            },
            length=1,
            cv=2,
            n_jobs=1,
            random_state=0,
            verbose=0,
        )

        automl.eoa_fit(X, y, max_generations=50, num_parents=2, time_limit=0.0001)

        self.assertEqual(automl.termination_reason, "time_limit")
        self.assertEqual(automl.summary_["termination_reason"], "time_limit")
        self.assertEqual(automl.summary_["budget"]["time_limit"], 0.0001)
        self.assertGreaterEqual(automl.summary_["budget"]["iterations"], 1)
        self.assertIsNotNone(automl.summary_["budget"]["elapsed_seconds"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
