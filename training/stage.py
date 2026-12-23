"""Copy source only into a new external working directory."""
import argparse
from pathlib import Path
from shutil import copy2


def stage(profile, destination):
    root = Path(__file__).resolve().parent
    destination = destination.resolve()
    if destination.is_relative_to(root.parent):
        raise ValueError("Choose a directory outside the checkout")
    sources = {}
    if profile == "qwen9b":
        runtime = root / "qwen4b" / "runtime"
        for path in [runtime / "prepare.py", *runtime.glob("t2p/*.py"), *runtime.glob("scripts/*.py")]:
            sources[path.relative_to(runtime.parent)] = path
    base = root / profile
    for path in base.rglob("*"):
        if path.suffix in {".py", ".sh"} and path.relative_to(base).parts[0] in {"runtime", "src", "paper"}:
            sources[path.relative_to(base)] = path
    destination.mkdir(parents=True, exist_ok=False)
    for relative, source in sources.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, target)
    for folder in ("logs", "src/opd"):
        (destination / folder).mkdir(exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["qwen4b", "qwen9b"])
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.profile, args.destination)
