#!/usr/bin/env python3
"""pFPS-QBC descriptors: workflow/utils/extract.py from the run's snapshot, with the e3nn backend.

extract.py builds its MACE calculator with cuEquivariance. On the V100 cards the e3nn backend gives the
same mean node features (max |diff| 3.6e-7 at feature scale 2.35 on 200 pool frames, GPU smoke test
2026-12-05) and ran 200 frames in 7.7 s against 42 s. Only this process is patched; extract.py is not edited.

  python pfps_extract.py SNAPSHOT_DIR <extract.py arguments>
"""
import sys

sys.path.insert(0, sys.argv[1])
from mace.calculators import MACECalculator  # noqa: E402
from workflow.utils import extract  # noqa: E402


def e3nn_calculator(model_path, device):
    return MACECalculator(model_paths=model_path, device=device, default_dtype="float32", enable_cueq=False)


extract._build_calculator = e3nn_calculator
sys.argv = ["extract.py"] + sys.argv[2:]
extract.main()
