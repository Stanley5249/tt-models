# csvdiff

    python csvdiff.py old.csv new.csv

Prints `+ id` for added rows, `- id` for removed rows and `~ id column: old -> new` for changed rows. The exit status is 1 when the files differ.
