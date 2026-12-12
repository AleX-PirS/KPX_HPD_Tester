"""Public campaign entry points."""

from .campaign import execute


def run_fast(**kwargs):
    return execute("fast", **kwargs)


def run_full_single(**kwargs):
    return execute("full_single", **kwargs)


def run_full_all(**kwargs):
    return execute("full_all", **kwargs)


def run_statistical(**kwargs):
    return execute("statistical", **kwargs)


def run_neural(**kwargs):
    return execute("neural", **kwargs)


def run_scurves(**kwargs):
    return execute("scurves", **kwargs)


def run_verification(**kwargs):
    return execute("verification", **kwargs)


def run_semifull(**kwargs):
    return execute("semifull", **kwargs)


def run_allinclusive(**kwargs):
    return execute("allinclusive", **kwargs)


def run_analysis(**kwargs):
    return execute("analysis", **kwargs)


__all__ = ["run_fast","run_full_single","run_full_all","run_statistical","run_neural",
           "run_scurves","run_verification","run_semifull","run_allinclusive","run_analysis"]
