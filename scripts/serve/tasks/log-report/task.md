Write `report.py`, a command line tool that uses only the standard library. `python report.py access.log` prints one JSON object to stdout:

- `requests`: the number of valid lines
- `skipped`: the number of other lines that are not blank
- `by_status`: requests per status class, such as `{"2xx": 10}`, only with classes that occur
- `slowest`: the 3 paths with the highest 95th percentile of the duration, as objects with `path`, `p95_ms` and `count`, slowest first, and ties in the order of the path. Use the nearest-rank percentile. Leave the query string out of the path.
- `busiest_minute`: the minute with the most requests in UTC, such as `2026-03-01T10:05Z`, the earliest one on a tie, or `null`

The format is described in `FORMAT.md` and there is an example in `access.log`. Check your tool on it.
