#!/usr/bin/env python
"""Model-swap re-validation CLI (thin wrapper over ``paperparse_ext.swapcheck.main``).

usage: swap_check.py --profile PATH [--base-url URL] [--out DIR] [--dry-run]
"""
import sys

from paperparse_ext.swapcheck import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
