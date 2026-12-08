#!/usr/bin/env python3
"""Progressive CNF-QBC (pCNF-QBC): a CNF density gate that opens on a log-N schedule until pure QBC."""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from workflow.utils.cnf_engine import main


if __name__ == "__main__":
    main(method="pcnf_qbc", entrypoint=Path(__file__).resolve())
