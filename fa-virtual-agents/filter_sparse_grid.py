#!/usr/bin/env python3
"""
filter_sparse_grid.py

Read CSV from stdin or a file with columns:
  index,row,col,lat,lon

Keep only rows where:
  row % ROW_STEP == ROW_OFFSET
  and
  col % COL_STEP == COL_OFFSET

Example: row_step=3, row_offset=2, col_step=2, col_offset=1
gives rows 2,5,8,11 and cols 1,3,5,7,9.
"""

import csv
import sys
from typing import Optional, TextIO


ROW_STEP = 3
ROW_OFFSET = 2
COL_STEP = 2
COL_OFFSET = 1


def open_input(path: Optional[str]) -> TextIO:
    if not path or path == "-":
        return sys.stdin
    return open(path, "r", encoding="utf-8")


def main() -> None:
    input_path = sys.argv[1] if len(sys.argv) > 1 else None

    with open_input(input_path) as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            print("Error: input has no header", file=sys.stderr)
            sys.exit(1)

        required = {"index", "row", "col", "lat", "lon"}
        missing = required - set(fieldnames)
        if missing:
            print(
                f"Error: input missing columns: {', '.join(sorted(missing))}",
                file=sys.stderr,
            )
            sys.exit(1)

        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            try:
                r = int(row["row"])
                c = int(row["col"])
            except ValueError:
                continue

            if (r % ROW_STEP == ROW_OFFSET) and (c % COL_STEP == COL_OFFSET):
                writer.writerow(row)


if __name__ == "__main__":
    main()
