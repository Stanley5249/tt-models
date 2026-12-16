# Access log

One request per line, with fields that are separated by single spaces:

    <time> <method> <target> <status> <duration>

- `time`: ISO 8601 with an offset, such as `2026-03-01T10:05:12+01:00` or `...Z`
- `method`: upper case letters
- `target`: starts with `/` and may have a query string
- `status`: three digits, 100 to 599
- `duration`: a number with the unit `ms` or `s`, such as `12ms`, `0.5s` or `3.25ms`

A line that does not match is skipped.
