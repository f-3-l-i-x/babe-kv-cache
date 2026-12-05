"""The ctypes mirrors have the frozen sizes of the C ABI 1.0 (tests/abi/abi_v1_0.def)
and of the facade structs (tests/abi/host_v1_0.def)."""

import ctypes
import os
import re

import babe_kv_ctypes as bk


def test_struct_sizes():
    assert ctypes.sizeof(bk.Error) == 264
    assert ctypes.sizeof(bk.TensorView) == 88
    assert ctypes.sizeof(bk.LayerSpec) == 32
    assert ctypes.sizeof(bk.ModelSpec) == 72
    assert ctypes.sizeof(bk.Params) == 56
    assert ctypes.sizeof(bk.Ubatch) == 88
    assert ctypes.sizeof(bk.MemoryInfo) == 72
    assert ctypes.sizeof(bk.FactoryInfo) == 80


def test_library_version(lib):
    # CTest passes project(VERSION) as BABE_KV_VERSION; the release literal
    # is pinned once, in Version.ReleaseIs010 (tests/plugin/version_test.cpp).
    version = lib.babe_kv_version().decode()
    assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
    expected = os.environ.get("BABE_KV_VERSION")
    if expected:
        assert version == expected
    assert lib.babe_kv_status_name(bk.E_NO_SLOT) == b"E_NO_SLOT"
