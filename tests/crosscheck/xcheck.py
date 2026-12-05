"""ctypes bindings for the crosscheck (docs/plan.md 13.8 item 1).

Two libraries are loaded:

* babe: the host C facade libbabe_kv_host.so (path in BABE_KV_HOST_LIB, set
  by CTest), functions babe_kv_fp32_to_fp16_row, babe_kv_fp16_to_fp32_row
  and babe_kv_quantize_row_q8_0.
* ggml: libggml-base.so and libggml-cpu.so as shipped by llama-cpp-python
  (a binary build of llama.cpp; nothing is built from llama.cpp sources).
  The directory is BABE_KV_GGML_LIB_DIR if set, otherwise the lib/
  directory of the installed llama_cpp package (found without importing
  it). Without the libraries the tests are skipped.

Exports used (verified with nm -D on llama-cpp-python 0.3.38, semantics.md
S-92 and S-93):

  libggml-base.so  ggml_fp32_to_fp16_row, ggml_fp16_to_fp32_row (software
                   converter), quantize_row_q8_0_ref, ggml_quantize_chunk
                   (for q8_0: quantize_q8_0 -> quantize_row_q8_0_ref)
  libggml-cpu.so   ggml_cpu_init, ggml_get_type_traits_cpu,
                   ggml_cpu_fp32_to_fp16 (F16C), quantize_row_q8_0 (SIMD),
                   the from_float functions that set_rows / cpy use for the
                   KV cache writes
"""

import ctypes
import importlib.util
import os

GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
QK8_0 = 32
BLOCK_Q8_0 = 34  # fp16 d + 32 int8


def ggml_lib_dir():
    """Directory of libggml-base.so / libggml-cpu.so, or None."""
    env = os.environ.get("BABE_KV_GGML_LIB_DIR")
    if env:
        return env if os.path.isfile(os.path.join(env, "libggml-base.so")) else None
    try:
        spec = importlib.util.find_spec("llama_cpp")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for loc in spec.submodule_search_locations:
        cand = os.path.join(loc, "lib")
        if os.path.isfile(os.path.join(cand, "libggml-base.so")):
            return cand
    return None


def llama_cpp_python_version():
    try:
        from importlib.metadata import version
        return version("llama_cpp_python")
    except Exception:  # noqa: BLE001 - informational only
        return "unknown"


_VP = ctypes.c_void_p
_I64 = ctypes.c_int64


class TypeTraitsCpu(ctypes.Structure):
    """struct ggml_type_traits_cpu (ggml/include/ggml-cpu.h)."""
    _fields_ = [("from_float", _VP), ("vec_dot", _VP), ("vec_dot_type", ctypes.c_int),
                ("nrows", _I64)]


class Ggml:
    def __init__(self, lib_dir):
        self.lib_dir = lib_dir
        # base first: libggml-cpu.so needs libggml-base.so.1 (same soname)
        self.base = ctypes.CDLL(os.path.join(lib_dir, "libggml-base.so"), mode=ctypes.RTLD_GLOBAL)
        self.cpu = ctypes.CDLL(os.path.join(lib_dir, "libggml-cpu.so"), mode=ctypes.RTLD_GLOBAL)
        b, c = self.base, self.cpu
        for f in (b.ggml_fp32_to_fp16_row, b.ggml_fp16_to_fp32_row, b.quantize_row_q8_0_ref,
                  c.ggml_cpu_fp32_to_fp16, c.ggml_cpu_fp16_to_fp32, c.quantize_row_q8_0):
            f.argtypes = [_VP, _VP, _I64]
            f.restype = None
        b.ggml_quantize_chunk.argtypes = [ctypes.c_int, _VP, _VP, _I64, _I64, _I64, _VP]
        b.ggml_quantize_chunk.restype = ctypes.c_size_t
        c.ggml_cpu_init.argtypes = []
        c.ggml_cpu_init.restype = None
        c.ggml_get_type_traits_cpu.argtypes = [ctypes.c_int]
        c.ggml_get_type_traits_cpu.restype = ctypes.POINTER(TypeTraitsCpu)
        c.ggml_cpu_init()

    def from_float(self, ggml_type):
        """Address of the CPU backend's from_float for a type (set_rows)."""
        return self.cpu.ggml_get_type_traits_cpu(ggml_type).contents.from_float

    @staticmethod
    def address(fn):
        return ctypes.cast(fn, _VP).value


class Babe:
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        l = self.lib  # noqa: E741
        for f in (l.babe_kv_fp32_to_fp16_row, l.babe_kv_fp16_to_fp32_row):
            f.argtypes = [_VP, _VP, _I64]
            f.restype = None
        l.babe_kv_quantize_row_q8_0.argtypes = [_VP, _VP, _I64]
        l.babe_kv_quantize_row_q8_0.restype = ctypes.c_int32


def ptr(a):
    """Data pointer of a contiguous numpy array."""
    return ctypes.c_void_p(a.ctypes.data)
