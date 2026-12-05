#!/usr/bin/env python3
"""Reader for the released analysis-ready archive in data_release/."""
import csv
import os

import numpy as np

DIRNAME = "data_release"


def _root(here):
    return os.path.join(here, DIRNAME)


def available(here):
    r = _root(here)
    return os.path.isfile(os.path.join(r, "manifest.csv")) and os.path.isdir(os.path.join(r, "series"))


def load(here, matched_only=False):
    """name -> (values, collection), matching the loaders' return shape."""
    r = _root(here)
    out = {}
    with open(os.path.join(r, "manifest.csv")) as f:
        for row in csv.DictReader(f):
            if matched_only and row["in_matched_47"] != "1":
                continue
            vals = []
            with open(os.path.join(r, "series", row["series"] + ".csv")) as g:
                for rec in csv.DictReader(g):
                    vals.append(float(rec["y"]))
            out[row["series"]] = (np.asarray(vals, float), row["collection"])
    return out
