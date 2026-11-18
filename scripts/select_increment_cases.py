"""Select N new case_ids for incremental replay, excluding existing pilot cases.

Reads train_sequences.json, generates all case_ids in global_index order,
removes any case_ids already present in existing replay files, and writes
the first --count new ones to a line-delimited text file.

Each line of the output is:  global_index<TAB>case_id<TAB>user<TAB>position
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def case_id(user, position):
    return hashlib.sha256((user + ":" + str(position)).encode()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-seq", required=True,
                        help="Path to processed train_sequences.json")
    parser.add_argument("--exclude", nargs="+", required=True,
                        help="One or more existing replay .jsonl files whose case_ids should be excluded")
    parser.add_argument("--count", type=int, default=18000,
                        help="Number of new cases to select")
    parser.add_argument("--output", required=True,
                        help="Output .txt path, one case per line")
    args = parser.parse_args()

    # Build exclusion set
    excluded = set()
    for path in args.exclude:
        p = Path(path)
        if not p.exists():
            print(f"[select] WARNING: exclude file not found: {p}", file=sys.stderr)
            continue
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    excluded.add(row["case_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    print(f"[select] excluded {len(excluded)} existing case_ids from {len(args.exclude)} files",
          file=sys.stderr)

    # Iterate train_sequences in order, pick new cases
    sequences = json.loads(Path(args.train_seq).read_text())
    selected = []
    gi = 0
    total = 0
    for user, seq in sequences.items():
        for position in range(1, len(seq)):
            cid = case_id(user, position)
            total += 1
            if cid not in excluded:
                selected.append((gi, cid, user, position))
                if len(selected) >= args.count:
                    break
            gi += 1
        if len(selected) >= args.count:
            break

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for gi, cid, user, pos in selected:
            f.write(f"{gi}\t{cid}\t{user}\t{pos}\n")

    print(f"[select] scanned {total} positions, selected {len(selected)} new cases → {args.output}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
