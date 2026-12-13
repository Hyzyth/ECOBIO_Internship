#!/usr/bin/env python3
"""Visualize what a trained model learned. Thin wrapper around
flyscope.models.explain; see that module for the per-architecture panels."""

from flyscope.models.explain import main

if __name__ == "__main__":
    main()
