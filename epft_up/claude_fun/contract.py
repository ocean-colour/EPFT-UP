"""Stage-to-stage data contract (cf_design.md, A4.1).

Owned by Stage 1; read-only for every other stage. Every stage calls
``check_contract`` on any spectra-label dataset it reads or writes, so a
schema change shows up as a failing assertion instead of a silent misread.
"""
import json

import numpy as np

TAXA = ("pro", "syn", "peuk")

# Units strings are CF/UDUNITS-style ASCII so they survive netCDF round trips.
# PROPOSED (question Q1 for Billy): the exact strings.
REQUIRED_VARS = {
    # name: (dims, units)
    "rrs": (("sample", "wavelength"), "sr-1"),
    "sigma_rrs": (("sample", "wavelength"), "sr-1"),
    "sst": (("sample",), "degC"),
    "abundance": (("sample", "taxon"), "cells mL-1"),
    "censored": (("sample", "taxon"), "1"),
    "dl": (("sample", "taxon"), "cells mL-1"),
    "n_events": (("sample", "taxon"), "1"),
    "lat": (("sample",), "degrees_north"),
    "lon": (("sample",), "degrees_east"),
    "time": (("sample",), None),       # datetime64; xarray owns its encoding
    "station": (("sample",), None),
    "cruise": (("sample",), None),
}

OPTIONAL_VARS = {
    "member_rrs": (("sample", "member", "wavelength"), "sr-1"),
    "member_valid": (("sample", "member"), "1"),
}

PROVENANCE_KEYS = ("config", "input_hashes", "git_hash", "created")


def _fail(msg):
    raise AssertionError(f"check_contract: {msg}")


def _check_coords(ds):
    """Inputs: ds (xarray.Dataset). Outputs: None; raises AssertionError."""
    if "wavelength" not in ds.coords:
        _fail("missing coordinate 'wavelength'")
    if ds["wavelength"].attrs.get("units") != "nm":
        _fail("wavelength units must be 'nm'")
    if not np.all(np.diff(ds["wavelength"].values) > 0):
        _fail("wavelength must be strictly increasing")
    if "taxon" not in ds.coords or tuple(ds["taxon"].values) != TAXA:
        _fail(f"taxon coordinate must be {TAXA}")


def _check_var(ds, name, dims, units):
    """Inputs: ds, variable name, expected dims tuple, expected units (or None).
    Outputs: None; raises AssertionError on a mismatch."""
    if name not in ds:
        _fail(f"missing variable '{name}'")
    if ds[name].dims != dims:
        _fail(f"'{name}' has dims {ds[name].dims}, expected {dims}")
    if units is not None and ds[name].attrs.get("units") != units:
        _fail(f"'{name}' units {ds[name].attrs.get('units')!r}, expected {units!r}")


def _check_values(ds):
    """Cheap value checks that catch the label-encoding bugs we know about.
    Inputs: ds. Outputs: None; raises AssertionError."""
    if not np.issubdtype(ds["time"].dtype, np.datetime64):
        _fail("'time' must be datetime64 (UTC)")
    if ds["censored"].dtype != bool:
        _fail("'censored' must be boolean")
    ab, cen = ds["abundance"].values, ds["censored"].values
    # A4.1: abundance is 0 exactly where censored; never log10(0) downstream.
    if np.any(cen & (ab != 0)) or np.any(~cen & (ab == 0)):
        _fail("abundance must be 0 exactly where censored")
    finite = np.isfinite(ds["rrs"].values)
    sig = ds["sigma_rrs"].values
    if np.any(finite & ~(sig > 0)):
        _fail("sigma_rrs must be > 0 wherever rrs is present")


def _check_provenance(ds):
    """Inputs: ds. Outputs: None; raises AssertionError."""
    try:
        prov = json.loads(ds.attrs["provenance"])
    except (KeyError, TypeError, ValueError):
        _fail("global attribute 'provenance' missing or not JSON")
    missing = [k for k in PROVENANCE_KEYS if k not in prov]
    if missing:
        _fail(f"provenance lacks keys {missing}")


def check_contract(ds):
    """Assert that ``ds`` follows the A4.1 spectra-label layout.

    Inputs: ds (xarray.Dataset). Extra variables (e.g. ``dt_hours`` on the
    transfer set) are allowed; required ones must match name, dims and units.
    Outputs: None. Raises AssertionError with the first violation found.
    """
    _check_coords(ds)
    for name, (dims, units) in REQUIRED_VARS.items():
        _check_var(ds, name, dims, units)
    for name, (dims, units) in OPTIONAL_VARS.items():
        if name in ds:
            _check_var(ds, name, dims, units)
    _check_values(ds)
    _check_provenance(ds)
