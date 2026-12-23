#!/usr/bin/env python3
# /// script
# requires-python = ">=3.8"
# dependencies = []
# ///
"""Generate the packaging/alphafold wrapper."""
import argparse
import logging
import os
from pathlib import Path

TEMPLATE = """#!/bin/bash
SIF=/reboxitory/data/alphafold/@VERS@/alphafold.sif
if [ -e "$SIF" ]; then
    exec /usr/bin/python3 /usr/software/alphafold/alphafold.py --singularity-container "$SIF" "$@"
else
    echo "$SIF not present, contact support@nmrbox.org or file ticket from VM notifier menu"
    exit 92
fi
"""

PACKAGING = Path(__file__).resolve().parent


def executable(path: str, flags: int) -> int:
    return os.open(path, flags, mode=0o755)


def main():
    logging.basicConfig()
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('version', help="Program version number")
    args = parser.parse_args()
    with open(PACKAGING / 'alphafold', 'w', opener=executable) as f:
        f.write(TEMPLATE.replace('@VERS@', args.version))


if __name__ == '__main__':
    main()
