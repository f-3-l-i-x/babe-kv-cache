"""ctypes bindings of the host C facade (include/babe_kv/c/babe_kv_host.h).

Only what the Python tests need. The library is libbabe_kv_host.so, whose
path comes from the environment variable BABE_KV_HOST_LIB (set by CTest).
The struct layouts mirror the C headers (LP64); test_layout.py checks the
sizes against the frozen values of tests/abi/abi_v1_0.def and host_v1_0.def.
"""

import ctypes
import os

# status codes and constants (babe_kv_types.h)
OK = 0
E_INVALID = -1
E_NO_SLOT = -2
E_UNSUPPORTED = -3
E_REFUSED = -4
E_STATE = -6
E_INVALID_BATCH = -11
E_STATE_MISMATCH = -12

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8_0 = 8
LAYER_ATTN_FULL = 1
LAYER_ATTN_SWA = 2
LAYER_RECURRENT = 3
PARAM_UNIFIED = 1
PARAM_SWA_FULL = 4
SWA_STANDARD = 1
STATE_ALL = 0
STATE_PARTIAL_ONLY = 1
MODEL_CAUSAL = 1
MODEL_HAS_ROPE = 4
MASK_CAUSAL = 1
WHICH_K = 0
WHICH_V = 1
WHICH_R = 0
WHICH_S = 1
KIND_ATTENTION = 0
KIND_ATTENTION_SWA = 1
KIND_RECURRENT = 2
KIND_HYBRID = 3
CAP_ATTN_FULL = 1
CAP_RECURRENT = 4


class Error(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("code", ctypes.c_int32),
                ("message", ctypes.c_char * 256)]


class TensorView(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("dtype", ctypes.c_uint32),
                ("buffer_kind", ctypes.c_uint32), ("reserved", ctypes.c_uint32),
                ("data", ctypes.c_void_p), ("ne", ctypes.c_int64 * 4),
                ("nb", ctypes.c_uint64 * 4)]


class LayerSpec(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("kind", ctypes.c_uint32),
                ("n_head_kv", ctypes.c_uint32), ("head_dim_k", ctypes.c_uint32),
                ("head_dim_v", ctypes.c_uint32), ("n_embd_r", ctypes.c_uint32),
                ("n_embd_s", ctypes.c_uint32), ("kv_reuse_from", ctypes.c_int32)]


class ModelSpec(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("reserved0", ctypes.c_uint32),
                ("arch", ctypes.c_char_p), ("n_layer", ctypes.c_uint32),
                ("layer_spec_size", ctypes.c_uint32), ("layers", ctypes.POINTER(LayerSpec)),
                ("swa_type", ctypes.c_uint32), ("n_swa", ctypes.c_uint32),
                ("n_pos_per_token", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("rope_n_rot", ctypes.c_int32), ("rope_mode", ctypes.c_int32),
                ("rope_freq_base", ctypes.c_float), ("rope_freq_scale", ctypes.c_float),
                ("fingerprint", ctypes.c_uint64)]


class Params(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("kv_size", ctypes.c_uint32),
                ("n_seq_max", ctypes.c_uint32), ("n_ubatch", ctypes.c_uint32),
                ("type_k", ctypes.c_uint32), ("type_v", ctypes.c_uint32),
                ("flags", ctypes.c_uint32), ("n_kv_pad", ctypes.c_uint32),
                ("rs_size", ctypes.c_uint32), ("n_options", ctypes.c_uint32),
                ("option_size", ctypes.c_uint32), ("reserved", ctypes.c_uint32),
                ("options", ctypes.c_void_p)]


class Ubatch(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("n_tokens", ctypes.c_uint32),
                ("n_seq_tokens", ctypes.c_uint32), ("n_seqs", ctypes.c_uint32),
                ("n_seqs_unq", ctypes.c_uint32), ("equal_seqs", ctypes.c_uint32),
                ("n_seq_idx", ctypes.c_uint32), ("reserved", ctypes.c_uint32),
                ("pos", ctypes.POINTER(ctypes.c_int32)),
                ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
                ("seq_id", ctypes.c_void_p), ("seq_id_unq", ctypes.POINTER(ctypes.c_int32)),
                ("seq_idx", ctypes.POINTER(ctypes.c_int32)),
                ("output", ctypes.POINTER(ctypes.c_int8)),
                ("batch_idx", ctypes.POINTER(ctypes.c_uint32))]


class MemoryInfo(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("kind", ctypes.c_uint32),
                ("name", ctypes.c_char_p), ("version", ctypes.c_char_p),
                ("origin", ctypes.c_char_p), ("state_format_id", ctypes.c_char_p),
                ("caps", ctypes.c_uint64), ("n_stream", ctypes.c_uint32),
                ("unified", ctypes.c_uint32), ("swa_type", ctypes.c_uint32),
                ("n_swa", ctypes.c_uint32), ("n_seq_max", ctypes.c_uint32),
                ("can_shift", ctypes.c_uint32)]


class FactoryInfo(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("n_arch_bindings", ctypes.c_uint32),
                ("name", ctypes.c_char_p), ("version", ctypes.c_char_p),
                ("description", ctypes.c_char_p), ("origin", ctypes.c_char_p),
                ("state_format_id", ctypes.c_char_p), ("caps", ctypes.c_uint64),
                ("arch_bindings", ctypes.c_void_p), ("layer_kind_bindings", ctypes.c_void_p),
                ("n_layer_kind_bindings", ctypes.c_uint32), ("reserved", ctypes.c_uint32)]


IO_WRITE = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)
IO_READ = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)


class Io(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("reserved", ctypes.c_uint32),
                ("user", ctypes.c_void_p), ("write", IO_WRITE), ("read", IO_READ)]


class BytesSink:
    """babe_kv_io that appends to a bytearray (keep the object alive while used)."""

    def __init__(self):
        self.data = bytearray()

        def write(_user, src, n):
            self.data += ctypes.string_at(src, n)
            return OK

        self.io = Io(ctypes.sizeof(Io), 0, None, IO_WRITE(write), IO_READ())


class BytesSource:
    """babe_kv_io that reads from bytes; a short read is E_IO (-10)."""

    def __init__(self, data):
        self.data = bytes(data)
        self.at = 0

        def read(_user, dst, n):
            if self.at + n > len(self.data):
                return -10
            ctypes.memmove(dst, self.data[self.at:self.at + n], n)
            self.at += n
            return OK

        self.io = Io(ctypes.sizeof(Io), 0, None, IO_WRITE(), IO_READ(read))


P = ctypes.c_void_p
PP = ctypes.POINTER(ctypes.c_void_p)
ERR = ctypes.POINTER(Error)
I32 = ctypes.c_int32
U32 = ctypes.c_uint32

# name: (restype, argtypes)
_SIGNATURES = {
    "babe_kv_version": (ctypes.c_char_p, []),
    "babe_kv_status_name": (ctypes.c_char_p, [I32]),
    "babe_kv_spec_classify": (I32, [ctypes.POINTER(ModelSpec), ctypes.POINTER(U32), ERR]),
    "babe_kv_estimate_bytes": (I32, [ctypes.POINTER(ModelSpec), ctypes.POINTER(Params),
                                     ctypes.POINTER(ctypes.c_uint64), ERR]),
    "babe_kv_registry_create": (I32, [PP, ERR]),
    "babe_kv_registry_load_plugin": (I32, [P, ctypes.c_char_p, ctypes.POINTER(U32), ERR]),
    "babe_kv_registry_destroy": (None, [P]),
    "babe_kv_registry_count": (U32, [P]),
    "babe_kv_registry_info": (I32, [P, U32, ctypes.POINTER(FactoryInfo), ERR]),
    "babe_kv_create": (I32, [P, ctypes.POINTER(ModelSpec), ctypes.POINTER(Params),
                             ctypes.c_char_p, PP, ERR]),
    "babe_kv_create_from_plugin": (I32, [ctypes.c_char_p, ctypes.c_char_p,
                                         ctypes.POINTER(ModelSpec), ctypes.POINTER(Params),
                                         PP, ERR]),
    "babe_kv_destroy": (None, [P]),
    "babe_kv_info": (I32, [P, ctypes.POINTER(MemoryInfo), ERR]),
    "babe_kv_decode_begin": (I32, [P, U32, ctypes.POINTER(I32), ctypes.POINTER(I32), P,
                                   ctypes.POINTER(ctypes.c_int8), U32, PP, ERR]),
    "babe_kv_decode_apply": (I32, [P, ERR]),
    "babe_kv_decode_next": (I32, [P]),
    "babe_kv_decode_end": (None, [P]),
    "babe_kv_decode_ubatch": (I32, [P, ctypes.POINTER(Ubatch)]),
    "babe_kv_decode_n_stream": (U32, [P]),
    "babe_kv_decode_stream_tokens": (I32, [P, U32, ctypes.POINTER(ctypes.POINTER(U32)),
                                           ctypes.POINTER(U32)]),
    "babe_kv_decode_slot_indices": (I32, [P, U32, ctypes.POINTER(ctypes.POINTER(U32)),
                                          ctypes.POINTER(U32)]),
    "babe_kv_decode_get_n_kv": (U32, [P, I32]),
    "babe_kv_decode_cpy_kv": (I32, [P, I32, U32, ctypes.POINTER(TensorView)]),
    "babe_kv_decode_get_kv": (I32, [P, I32, U32, U32, ctypes.POINTER(TensorView)]),
    "babe_kv_decode_set_input_kq_mask": (I32, [P, I32, U32, ctypes.POINTER(ctypes.c_float),
                                               ctypes.c_uint64, U32]),
    "babe_kv_decode_has_recr_layer": (U32, [P, I32]),
    "babe_kv_decode_recr_cell": (I32, [P, U32, ctypes.POINTER(I32), ctypes.POINTER(I32)]),
    "babe_kv_decode_get_rs": (I32, [P, I32, U32, ctypes.POINTER(TensorView)]),
    "babe_kv_seq_rm": (I32, [P, I32, I32, I32, ERR]),
    "babe_kv_can_seq_rm": (I32, [P, I32, I32, I32, ERR]),
    "babe_kv_seq_cp": (I32, [P, I32, I32, I32, I32, ERR]),
    "babe_kv_seq_div": (I32, [P, I32, I32, I32, I32, ERR]),
    "babe_kv_update": (I32, [P, P, U32, ctypes.POINTER(I32), ERR]),
    "babe_kv_seq_keep": (I32, [P, I32, ERR]),
    "babe_kv_seq_add": (I32, [P, I32, I32, I32, I32, ERR]),
    "babe_kv_update_rope": (I32, [P, U32, ctypes.POINTER(I32), ERR]),
    "babe_kv_seq_pos_range": (I32, [P, I32, ctypes.POINTER(I32), ctypes.POINTER(I32), ERR]),
    "babe_kv_state_digest": (I32, [P, ctypes.POINTER(ctypes.c_uint64), ERR]),
    "babe_kv_state_write": (I32, [P, ctypes.POINTER(Io), I32, U32, ERR]),
    "babe_kv_state_read": (I32, [P, ctypes.POINTER(Io), I32, U32, ERR]),
    "babe_kv_state_size": (I32, [P, I32, U32, ctypes.POINTER(ctypes.c_uint64), ERR]),
    "babe_kv_check_invariants": (I32, [P, ERR]),
    "babe_kv_fp32_to_fp16_row": (None, [P, P, ctypes.c_int64]),
    "babe_kv_fp16_to_fp32_row": (None, [P, P, ctypes.c_int64]),
    "babe_kv_quantize_row_q8_0": (I32, [P, P, ctypes.c_int64]),
    "babe_kv_dequantize_row_q8_0": (I32, [P, P, ctypes.c_int64]),
}


class RecSpec:
    """A model spec whose layers are all recurrent (r / s widths per layer,
    f32 states, no RoPE) and its params: the memory class recurrent."""

    def __init__(self, widths, n_seq_max=1, n_ubatch=8, rs_size=0, arch=b"python-recurrent"):
        self.layers = (LayerSpec * len(widths))()
        for l, (n_r, n_s) in zip(self.layers, widths):
            l.struct_size = ctypes.sizeof(LayerSpec)
            l.kind = LAYER_RECURRENT
            l.n_embd_r = n_r
            l.n_embd_s = n_s
            l.kv_reuse_from = -1
        self.spec = ModelSpec()
        self.spec.struct_size = ctypes.sizeof(ModelSpec)
        self.spec.arch = arch
        self.spec.n_layer = len(widths)
        self.spec.layer_spec_size = ctypes.sizeof(LayerSpec)
        self.spec.layers = ctypes.cast(self.layers, ctypes.POINTER(LayerSpec))
        self.spec.n_pos_per_token = 1
        self.spec.flags = MODEL_CAUSAL
        self.params = Params()
        self.params.struct_size = ctypes.sizeof(Params)
        self.params.kv_size = 16
        self.params.n_seq_max = n_seq_max
        self.params.n_ubatch = n_ubatch
        self.params.type_k = DTYPE_F32
        self.params.type_v = DTYPE_F32
        self.params.n_kv_pad = 1
        self.params.rs_size = rs_size
        self.params.option_size = 24


def load(path=None):
    """Loads libbabe_kv_host.so and declares the signatures."""
    path = path or os.environ["BABE_KV_HOST_LIB"]
    lib = ctypes.CDLL(path)
    for name, (res, args) in _SIGNATURES.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args
    return lib


def new_error():
    e = Error()
    e.struct_size = ctypes.sizeof(Error)
    return e


class BabeError(RuntimeError):
    def __init__(self, lib, status, err):
        self.status = status
        name = lib.babe_kv_status_name(status).decode()
        super().__init__(f"{name}: {err.message.decode(errors='replace')}")


def check(lib, status, err):
    if status != OK:
        raise BabeError(lib, status, err)


class Spec:
    """A model spec with n_layer full-attention layers and params (f32).
    swa_layers: indices of sliding-window layers (window swa_type / n_swa);
    a mix of full and sliding-window layers selects kv_iswa."""

    def __init__(self, n_layer, n_head_kv, head_dim, kv_size, n_seq_max=1, unified=False,
                 n_ubatch=512, dtype=DTYPE_F32, swa_layers=(), swa_type=SWA_STANDARD, n_swa=0,
                 swa_full=False):
        self.layers = (LayerSpec * n_layer)()
        for il, l in enumerate(self.layers):
            l.struct_size = ctypes.sizeof(LayerSpec)
            l.kind = LAYER_ATTN_SWA if il in swa_layers else LAYER_ATTN_FULL
            l.n_head_kv = n_head_kv
            l.head_dim_k = head_dim
            l.head_dim_v = head_dim
            l.kv_reuse_from = -1
        self.spec = ModelSpec()
        self.spec.struct_size = ctypes.sizeof(ModelSpec)
        self.spec.arch = b"python"
        self.spec.n_layer = n_layer
        self.spec.layer_spec_size = ctypes.sizeof(LayerSpec)
        self.spec.layers = ctypes.cast(self.layers, ctypes.POINTER(LayerSpec))
        self.spec.n_pos_per_token = 1
        self.spec.flags = MODEL_CAUSAL
        if swa_layers:
            self.spec.swa_type = swa_type
            self.spec.n_swa = n_swa
        self.params = Params()
        self.params.struct_size = ctypes.sizeof(Params)
        self.params.kv_size = kv_size
        self.params.n_seq_max = n_seq_max
        self.params.n_ubatch = n_ubatch
        self.params.type_k = dtype
        self.params.type_v = dtype
        self.params.flags = (PARAM_UNIFIED if unified else 0) | (PARAM_SWA_FULL if swa_full else 0)
        self.params.n_kv_pad = 1
        self.params.option_size = 24
