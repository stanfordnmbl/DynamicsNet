import argparse
import random
import shutil
from pathlib import Path
from typing import Dict, List, Set, Tuple

from cli.abstract_command import AbstractCommand

ALLOWED_EXTS = (".b3d", ".npy", ".osim", ".h5")
SPLITS = ("train", "dev", "test")


def parse_dataset_and_subject(stem: str) -> Tuple[str, str]:
    # "Camargo2021_AB07_split5" -> ("Camargo2021", "AB07")
    dataset, rest = stem.split("_", 1)
    subj = rest.split("_split", 1)[0]
    return dataset, subj


def companions(b3d: Path) -> List[Path]:
    # Move only same-stem companions that exist and are non-empty
    out = []
    for ext in ALLOWED_EXTS:
        p = b3d.with_suffix(ext)
        if p.exists() and p.is_file() and p.stat().st_size > 0:
            out.append(p)
    return out


def compute_splits(subjects: List[str], train_frac: float = 0.8) -> Dict[str, List[str]]:
    """
    Split subjects into train/dev/test.
    Guarantees:
      - if n == 1: all train
      - if n == 2: 1 train, 1 test (dev empty)  [common + avoids tiny dev]
      - if n >= 3: dev >= 1 and test >= 1
    """
    subjects = list(subjects)  # copy
    n = len(subjects)
    random.shuffle(subjects)

    if n <= 0:
        return {"train": [], "dev": [], "test": []}
    if n == 1:
        return {"train": subjects, "dev": [], "test": []}
    if n == 2:
        return {"train": [subjects[0]], "dev": [], "test": [subjects[1]]}
    if n == 3:
        return {"train": [subjects[0]], "dev": [subjects[1]], "test": [subjects[2]]}

    # Start from desired train size
    n_train = int(round(train_frac * n))

    # Leave room for at least 1 dev + 1 test
    n_train = min(max(1, n_train), n - 2)

    remaining = n - n_train

    # Split remaining roughly evenly, but guarantee at least 1 each
    n_dev = remaining // 2
    n_test = remaining - n_dev

    if n_dev == 0:
        n_dev, n_test = 1, remaining - 1
    if n_test == 0:
        n_test, n_dev = 1, remaining - 1

    return {
        "train": subjects[:n_train],
        "dev": subjects[n_train:n_train + n_dev],
        "test": subjects[n_train + n_dev:],
    }


class CreateSplitsCommand(AbstractCommand):
    def __init__(self):
        super().__init__()

    def register_subcommand(self, subparsers: argparse._SubParsersAction):
        p = subparsers.add_parser("create-splits", help="Create train/dev/test splits by subject per dataset.")
        p.add_argument("--data-folder", type=str, required=True)
        p.add_argument("--seed", type=int, default=42)

    def run(self, args: argparse.Namespace):
        if "command" in args and args.command != "create-splits":
            return False

        random.seed(args.seed)

        data_dir = Path(args.data_folder).expanduser().resolve()
        if not data_dir.exists():
            raise ValueError(f"Data dir does not exist: {data_dir}")

        out_dirs = {s: data_dir / s for s in SPLITS}
        for d in out_dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        # 1) gather candidate .b3d files
        b3ds: List[Path] = []
        dataset_subjects: Dict[str, Set[str]] = {}

        for b3d in data_dir.rglob("*.b3d"):
            if any(part.startswith(".") for part in b3d.parts):
                continue
            if any(part in SPLITS for part in b3d.parts):  # don't re-split already split data
                continue
            if b3d.stat().st_size == 0:
                continue

            b3ds.append(b3d)
            try:
                ds, subj = parse_dataset_and_subject(b3d.stem)
            except Exception:
                print(f"Skipping unparseable b3d: {b3d.name}")
                continue
            dataset_subjects.setdefault(ds, set()).add(subj)

        if not b3ds:
            print("No .b3d files found.")
            return True

        # 2) dataset->subject->split
        subj_split: Dict[str, Dict[str, str]] = {}
        for ds in sorted(dataset_subjects):
            subjects = sorted(dataset_subjects[ds])
            splits = compute_splits(subjects)

            print(f"\n{ds}: total subjs={len(subjects)} | "
                  f"train/dev/test={len(splits['train'])}/{len(splits['dev'])}/{len(splits['test'])}")

            subj_split[ds] = {s: "train" for s in splits["train"]}
            subj_split[ds].update({s: "dev" for s in splits["dev"]})
            subj_split[ds].update({s: "test" for s in splits["test"]})

        # 3) move b3d + companions
        for b3d in sorted(b3ds):
            try:
                ds, subj = parse_dataset_and_subject(b3d.stem)
            except Exception:
                continue
            split = subj_split.get(ds, {}).get(subj)
            if split is None:
                continue

            dst_dir = out_dirs[split]
            for src in companions(b3d):
                dst = dst_dir / src.name
                if dst.exists():
                    raise FileExistsError(f"Collision at destination: {dst}")
                shutil.move(str(src), str(dst))

        return True
    