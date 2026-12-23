import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(raw, out, min_rating=4, min_history=3, seed=42, metadata_availability=None):
    """Create positive event sequences; split by user before any model fitting."""
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    movies = {}
    with (raw / "movies.dat").open(encoding="latin-1") as handle:
        for line in handle:
            item, title, genres = line.rstrip("\n").split("::")
            movies[item] = {"title": title, "groups": genres.split("|"),
                            "metadata_source": "MovieLens 1M movies.dat",
                            "metadata_as_of": "unknown_static_catalog"}
    if metadata_availability is not None:
        metadata_availability = Path(metadata_availability)
        availability = json.loads(metadata_availability.read_text())
        for item, timestamp in availability.items():
            if item not in movies or type(timestamp) is not int or timestamp < 0:
                raise ValueError(f"Invalid metadata availability for catalog item {item}")
            movies[item].update(metadata_available_at=timestamp, metadata_as_of=timestamp,
                                availability_source=metadata_availability.name)
    events = defaultdict(list)
    with (raw / "ratings.dat").open() as handle:
        for row, line in enumerate(handle):
            user, item, rating, timestamp = line.rstrip("\n").split("::")
            if int(rating) >= min_rating and item in movies:
                events[user].append((int(timestamp), row, item))

    def bucket(user):
        digest = hashlib.sha256((str(seed) + ":" + user).encode()).digest()
        n = int.from_bytes(digest[:8], "big") % 100
        return "train" if n < 80 else "val" if n < 90 else "test"
    splits = {name: {} for name in ("train", "val", "test")}
    timestamps = {name: {} for name in splits}
    for user, sequence in events.items():
        if len(sequence) < min_history:
            continue
        name = bucket(user)
        ordered = sorted(sequence)
        splits[name][user] = [item for _, _, item in ordered]
        timestamps[name][user] = [timestamp for timestamp, _, _ in ordered]
    write_json(out / "items.json", movies)
    for name, data in splits.items():
        write_json(out / (name + "_sequences.json"), data)
        write_json(out / (name + "_timestamps.json"), timestamps[name])
    train_items = sorted({i for seq in splits["train"].values() for i in seq}, key=int)
    vocab = {item: index + 1 for index, item in enumerate(train_items)}
    write_json(out / "vocab.json", vocab)
    manifest = {
        "dataset": "MovieLens 1M", "interaction_definition": "rating >= %s" % min_rating,
        "event_semantics": "positive rating interaction, not a GUI click",
        "order": "rating timestamp ascending; source row breaks ties",
        "user_split": "SHA256(seed:user_id) mod 100; 80/10/10",
        "seed": seed, "min_history": min_history,
        "users": {k: len(v) for k, v in splits.items()},
        "events": {k: sum(map(len, v.values())) for k, v in splits.items()},
        "train_vocab_size": len(vocab),
        "catalog_items_with_verified_availability": sum("metadata_available_at" in item for item in movies.values()),
        "catalog_items": len(movies),
        "metadata_caveat": "Static movies.dat has no availability timestamp; only release-year and catalog fields are available. Replayed pages are simulated, never observed human pages.",
        "heldout_policy": "val/test users never train M1 or enter RAG memory",
    }
    write_json(out / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/ml-1m")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--min-rating", type=int, default=4)
    p.add_argument("--min-history", type=int, default=3)
    p.add_argument("--metadata-availability", type=Path,
                   help="JSON mapping item IDs to independently verified public metadata Unix timestamps")
    a = p.parse_args()
    print(json.dumps(prepare(a.raw, a.out, a.min_rating, a.min_history,
                             metadata_availability=a.metadata_availability), indent=2))
