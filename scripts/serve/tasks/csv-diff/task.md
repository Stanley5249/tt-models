`csvdiff.py` compares two CSV files by their `id` column. Add two options:

- `--key NAME`, which can be given several times, sets the columns that identify a row. The default stays `id`.
- `--json` prints one JSON object with the keys `added`, `removed` and `changed` instead of the text. `added` and `removed` are lists of rows as objects. `changed` is a list of objects with `key` (an object of the key columns) and `changes`, an object from the column to `[old, new]`.

A missing key column or the same key twice in one file must print a message to stderr and exit with status 2. The text output and the exit status for differences must stay as they are. Update the README and add tests that run with `python -m unittest`.
