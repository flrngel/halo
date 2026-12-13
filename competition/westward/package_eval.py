"""Build an inspectable reproducible evaluation archive for a checkout without the new scripts."""

import argparse
import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from choice import sha

ROOT = Path(__file__).resolve().parent


def build(dest):
    with ZipFile(dest, "w") as z:
        for src, name in [
            ("evaluate.py", "__main__.py"),
            ("choice.py", "choice.py"),
            ("simulator/drivers/local_vision/maneuver_features.py", "maneuver_features.py"),
        ]:
            info = ZipInfo(name)
            info.create_system = 3
            z.writestr(info, (ROOT / src).read_bytes())
    sys.stdout.write(sha(dest) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
