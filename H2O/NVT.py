#!/usr/bin/env python3
"""Run one fixed-volume water trajectory; defaults to 10 ps equilibration + 30 ps production."""
from NPT import main

if __name__ == '__main__':
    main('NVT')
