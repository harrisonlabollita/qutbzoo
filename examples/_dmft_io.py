"""Shared checkpointing for the example DMFT loops.

Writes are guarded by ``mpi.is_master_node()`` explicitly rather than with
``HDFArchiveInert``: the inert stand-in supports ``__setitem__`` but has no
``create_group`` and is not a context manager, so the usual
``A = HDFArchive(...) if master else HDFArchiveInert()`` idiom breaks as soon
as nested groups are written.
"""

from h5 import HDFArchive
from triqs.utility import mpi


def save(path, key, **data):
    """Write ``data`` into group ``key`` of ``path``. Master node only.

    Re-running a key overwrites it, so a restarted loop does not accumulate
    stale groups.
    """
    if not mpi.is_master_node():
        return
    with HDFArchive(path, "a") as A:
        if key in A:
            del A[key]
        A.create_group(key)
        for name, value in data.items():
            A[key][name] = value


def save_metadata(path, **data):
    """Write run-level parameters at the top level of the archive."""
    if not mpi.is_master_node():
        return
    with HDFArchive(path, "a") as A:
        for name, value in data.items():
            A[name] = value
