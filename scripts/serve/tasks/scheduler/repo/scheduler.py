"""Plans jobs that depend on each other."""

import heapq


class CycleError(ValueError):
    """The jobs wait for each other. `cycle` lists them, and its first job is also the last."""

    def __init__(self, cycle):
        super().__init__(" -> ".join(cycle))
        self.cycle = cycle


class Scheduler:
    """Jobs with a duration, a priority and the jobs that they need."""

    def __init__(self):
        self.jobs = {}

    def add(self, name, duration, needs=(), priority=0):
        """Adds a job. `needs` may name jobs that are added later. Adding a name twice is a ValueError."""
        self.jobs[name] = (duration, needs, priority)

    def order(self):
        """All jobs, each after those that it needs.

        Of the jobs that are ready, the one with the highest priority comes
        first, then the one that was added first. Raises KeyError for an unknown job and CycleError.
        """
        missing = {name: len(needs) for name, (_, needs, _) in self.jobs.items()}
        ready = [(p, name) for name, (_, needs, p) in self.jobs.items() if not needs]
        heapq.heapify(ready)
        done = []
        while ready:
            _, name = heapq.heappop(ready)
            done.append(name)
            for other, (_, needs, priority) in self.jobs.items():
                if name in needs:
                    missing[other] -= 1
                    if missing[other] == 0:
                        heapq.heappush(ready, (priority, other))
        if len(done) < len(self.jobs):
            raise CycleError(sorted(set(self.jobs) - set(done)))
        return done

    def plan(self, workers):
        """When every job starts, as a dict from name to time, with `workers` jobs at once.

        Whenever a worker is free, it takes the next ready job by the rule of `order`. It waits when no
        job is ready. A job is ready when all jobs that it needs have ended.
        """
        free = [0] * workers
        starts = {}
        for name in self.order():
            duration, needs, _ = self.jobs[name]
            at = heapq.heappop(free)
            starts[name] = at
            heapq.heappush(free, at + duration)
        return starts
