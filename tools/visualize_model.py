#!/usr/bin/env python3
"""Visualize what a trained model learned. Thin wrapper around
flyscope.models.explain; see that module for the per-architecture panels."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flyscope.models.explain import main

if __name__ == "__main__":
    main()
