"""Bounded dense two-T4 D1 qualification kit.

Nothing here trains a base model. `qualify` measures dense all-block D1 on a
real T4 pair, kills the worker tree, resumes, and writes one evidence JSON;
`dry_run` proves the harness and checker logic on CPU against a tiny model;
`package` builds the private Kaggle notebook Kriday runs.
"""
