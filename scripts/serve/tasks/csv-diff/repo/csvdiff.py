"""Compares two CSV files by their id."""

import argparse
import csv
import sys


def load(path):
    """Rows by id, in the order of the file."""
    with open(path, newline="") as file:
        return {row["id"]: row for row in csv.DictReader(file)}


def compare(old, new):
    """Yields (kind, id, details) for added, removed and changed rows."""
    for key, row in old.items():
        if key not in new:
            yield "removed", key, row
            continue
        changes = {
            name: (row.get(name), new[key].get(name))
            for name in [*row, *(n for n in new[key] if n not in row)]
            if row.get(name) != new[key].get(name)
        }
        if changes:
            yield "changed", key, changes
    for key, row in new.items():
        if key not in old:
            yield "added", key, row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    args = parser.parse_args(argv)
    found = list(compare(load(args.old), load(args.new)))
    for kind, key, details in found:
        if kind == "changed":
            text = ", ".join(f"{n}: {a} -> {b}" for n, (a, b) in details.items())
            print(f"~ {key} {text}")
        else:
            print(f"{'+' if kind == 'added' else '-'} {key}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
