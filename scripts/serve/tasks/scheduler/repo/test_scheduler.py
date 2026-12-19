import unittest

from scheduler import CycleError, Scheduler


class SchedulerTest(unittest.TestCase):
    def test_priority(self):
        s = Scheduler()
        s.add("low", 1)
        s.add("high", 1, priority=5)
        s.add("last", 1, needs=["low", "high"])
        self.assertEqual(s.order(), ["high", "low", "last"])

    def test_cycle(self):
        s = Scheduler()
        s.add("a", 1, needs=["b"])
        s.add("b", 1, needs=["a"])
        with self.assertRaises(CycleError) as caught:
            s.order()
        self.assertEqual(caught.exception.cycle[0], caught.exception.cycle[-1])
        self.assertEqual(len(caught.exception.cycle), 3)

    def test_plan_waits(self):
        s = Scheduler()
        s.add("a", 3)
        s.add("b", 1, needs=["a"])
        self.assertEqual(s.plan(2), {"a": 0, "b": 3})


if __name__ == "__main__":
    unittest.main()
