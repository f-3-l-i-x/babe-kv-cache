"""pytest configuration of the Python tests (docs/plan.md 13.8).

The tests run through the host C facade (libbabe_kv_host.so) via ctypes.
CTest passes the paths in the environment:
  BABE_KV_HOST_LIB          libbabe_kv_host.so
  BABE_KV_VERSION           project(VERSION), the expected babe_kv_version()
  BABE_KV_LOOPBACK_PLUGIN   the loopback plugin (babe.loopback.kv)
  BABE_KV_C_MINIMAL_PLUGIN  the pure C plugin (babe.c_minimal_kv)
Without them (e.g. a plain `pytest` call) the tests are skipped, as are the
numpy-based tests without numpy.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import babe_kv_ctypes as bk  # noqa: E402


@pytest.fixture(scope="session")
def lib():
    path = os.environ.get("BABE_KV_HOST_LIB")
    if not path:
        pytest.skip("BABE_KV_HOST_LIB is not set (configure with -DBABE_KV_PYTHON_TESTS=ON "
                    "and run through ctest -L python)")
    return bk.load(path)


def plugin(var):
    path = os.environ.get(var)
    if not path:
        pytest.skip(f"{var} is not set")
    return path.encode()


@pytest.fixture(scope="session")
def loopback_path():
    return plugin("BABE_KV_LOOPBACK_PLUGIN")


@pytest.fixture(scope="session")
def c_minimal_path():
    return plugin("BABE_KV_C_MINIMAL_PLUGIN")
