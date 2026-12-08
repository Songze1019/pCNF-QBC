#!/usr/bin/env python3
"""CNF maximum-NLL acquisition with online VASP labels for a configurable pool."""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from workflow.utils.cnf_engine import main


if __name__ == "__main__":
    main(method="cnf", entrypoint=Path(__file__).resolve())
