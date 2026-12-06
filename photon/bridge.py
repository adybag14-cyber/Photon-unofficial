"""Python ctypes binding to native photon_bridge.dll (linked against CUDA llama.dll)."""

from __future__ import annotations

import ctypes
import os
import weakref
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

DEFAULT_LLAMA_BIN_DIR = os.environ.get(
    "PHOTON_LLAMA_BIN_DIR",
    r"C:\Users\adyba\inkling-kernel-agent\v2-campaign\build-v2\bin",
)
DEFAULT_BRIDGE_DLL = os.environ.get(
    "PHOTON_BRIDGE_DLL",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "native",
        "bin",
        "photon_bridge.dll",
    ),
)

# Standard GGML types for KV cache selection (-1 = llama.cpp default f16)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_F8_E4M3 = 42

KV_TYPE_MAP = {
    "f32": GGML_TYPE_F32,
    "f16": GGML_TYPE_F16,
    "bf16": GGML_TYPE_BF16,
    "q8_0": GGML_TYPE_Q8_0,
    "q5_1": GGML_TYPE_Q5_1,
    "q5_0": GGML_TYPE_Q5_0,
    "q4_1": GGML_TYPE_Q4_1,
    "q4_0": GGML_TYPE_Q4_0,
    "f8_e4m3": GGML_TYPE_F8_E4M3,
}


def resolve_kv_type(kv_type: "int | str") -> int:
    if isinstance(kv_type, int):
        return kv_type
    key = kv_type.strip().lower()
    if key not in KV_TYPE_MAP:
        raise ValueError(f"Unsupported kv_type '{kv_type}'. Choose from {list(KV_TYPE_MAP)}")
    return KV_TYPE_MAP[key]


@dataclass
class ModelInfo:
    n_embd: int
    n_layer: int
    n_vocab: int
    n_head: int
    n_head_kv: int
    n_ctx_train: int


class _BridgeLib:
    _instance: Optional[ctypes.CDLL] = None
    _inited: bool = False

    @classmethod
    def get(cls, llama_bin_dir: str = DEFAULT_LLAMA_BIN_DIR, verbose: bool = False) -> ctypes.CDLL:
        if cls._instance is None:
            if os.name == "nt":
                os.add_dll_directory(llama_bin_dir)
                bridge_dir = os.path.dirname(DEFAULT_BRIDGE_DLL)
                os.add_dll_directory(bridge_dir)
                # Ensure ggml CUDA DLLs resolve from llama_bin_dir first
                os.environ["PATH"] = llama_bin_dir + os.pathsep + os.environ.get("PATH", "")
            lib = ctypes.CDLL(DEFAULT_BRIDGE_DLL)
            cls._configure_signatures(lib)
            cls._instance = lib
        if not cls._inited:
            cls._instance.pb_init(llama_bin_dir.encode("utf-8"), 1 if verbose else 0)
            cls._inited = True
        return cls._instance

    @staticmethod
    def _configure_signatures(lib: ctypes.CDLL) -> None:
        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_int32 = ctypes.c_int32
        c_uint32 = ctypes.c_uint32
        c_float = ctypes.c_float
        c_double = ctypes.c_double
        p_int32 = ctypes.POINTER(c_int32)
        p_float = ctypes.POINTER(c_float)
        p_double = ctypes.POINTER(c_double)

        lib.pb_init.argtypes = [c_char_p, ctypes.c_int]
        lib.pb_init.restype = None

        lib.pb_free.argtypes = []
        lib.pb_free.restype = None

        lib.pb_set_verbose.argtypes = [ctypes.c_int]
        lib.pb_set_verbose.restype = None

        lib.pb_load_model.argtypes = [c_char_p, c_int32]
        lib.pb_load_model.restype = c_void_p

        lib.pb_free_model.argtypes = [c_void_p]
        lib.pb_free_model.restype = None

        lib.pb_model_info.argtypes = [c_void_p, p_int32, p_int32, p_int32, p_int32, p_int32, p_int32]
        lib.pb_model_info.restype = None

        lib.pb_create_context.argtypes = [
            c_void_p, c_uint32, c_uint32, c_uint32, c_int32, c_int32, c_int32, c_int32, c_int32
        ]
        lib.pb_create_context.restype = c_void_p

        lib.pb_free_context.argtypes = [c_void_p]
        lib.pb_free_context.restype = None

        lib.pb_get_cuda_kv_mib.argtypes = [c_void_p]
        lib.pb_get_cuda_kv_mib.restype = c_double

        lib.pb_get_cpu_kv_mib.argtypes = [c_void_p]
        lib.pb_get_cpu_kv_mib.restype = c_double

        lib.pb_get_ctx_n_ctx.argtypes = [c_void_p]
        lib.pb_get_ctx_n_ctx.restype = c_int32

        lib.pb_get_ctx_init_log.argtypes = [c_void_p, c_char_p, c_int32]
        lib.pb_get_ctx_init_log.restype = c_int32

        lib.pb_clear_kv.argtypes = [c_void_p]
        lib.pb_clear_kv.restype = None

        lib.pb_tokenize.argtypes = [c_void_p, c_char_p, c_int32, p_int32, c_int32, c_int32, c_int32]
        lib.pb_tokenize.restype = c_int32

        lib.pb_detokenize.argtypes = [c_void_p, p_int32, c_int32, c_char_p, c_int32, c_int32, c_int32]
        lib.pb_detokenize.restype = c_int32

        lib.pb_is_eog.argtypes = [c_void_p, c_int32]
        lib.pb_is_eog.restype = c_int32

        lib.pb_get_chat_template.argtypes = [c_void_p, c_char_p, c_int32]
        lib.pb_get_chat_template.restype = c_int32

        lib.pb_prefill_tokens.argtypes = [c_void_p, p_int32, c_int32, c_int32, c_int32, p_double]
        lib.pb_prefill_tokens.restype = c_int32

        lib.pb_prefill_embd.argtypes = [c_void_p, p_float, c_int32, c_int32, c_int32, c_int32, p_double]
        lib.pb_prefill_embd.restype = c_int32

        lib.pb_sample_greedy.argtypes = [c_void_p]
        lib.pb_sample_greedy.restype = c_int32

        lib.pb_get_last_logits.argtypes = [c_void_p, p_float, c_int32]
        lib.pb_get_last_logits.restype = c_int32

        lib.pb_set_embeddings_mode.argtypes = [c_void_p, c_int32]
        lib.pb_set_embeddings_mode.restype = None

        lib.pb_extract_last_embedding.argtypes = [c_void_p, p_int32, c_int32, p_float, c_int32]
        lib.pb_extract_last_embedding.restype = c_int32

        lib.pb_decode_loop.argtypes = [
            c_void_p, c_int32, c_int32, p_int32, c_int32,
            c_float, c_int32, c_float, c_uint32, c_int32,
            p_int32, p_int32, p_double,
        ]
        lib.pb_decode_loop.restype = c_int32


class LlamaModel:
    """Managed GGUF model handle backed by CUDA llama.dll."""

    def __init__(
        self,
        model_path: str,
        n_gpu_layers: int = -1,
        llama_bin_dir: str = DEFAULT_LLAMA_BIN_DIR,
        verbose: bool = False,
    ) -> None:
        self.model_path = model_path
        self.lib = _BridgeLib.get(llama_bin_dir=llama_bin_dir, verbose=verbose)
        self.handle = self.lib.pb_load_model(model_path.encode("utf-8"), n_gpu_layers)
        if not self.handle:
            raise RuntimeError(f"Failed to load GGUF model: {model_path}")

        n_embd = ctypes.c_int32()
        n_layer = ctypes.c_int32()
        n_vocab = ctypes.c_int32()
        n_head = ctypes.c_int32()
        n_head_kv = ctypes.c_int32()
        n_ctx_train = ctypes.c_int32()
        self.lib.pb_model_info(
            self.handle,
            ctypes.byref(n_embd),
            ctypes.byref(n_layer),
            ctypes.byref(n_vocab),
            ctypes.byref(n_head),
            ctypes.byref(n_head_kv),
            ctypes.byref(n_ctx_train),
        )
        self.info = ModelInfo(
            n_embd=n_embd.value,
            n_layer=n_layer.value,
            n_vocab=n_vocab.value,
            n_head=n_head.value,
            n_head_kv=n_head_kv.value,
            n_ctx_train=n_ctx_train.value,
        )
        self._live_contexts: "weakref.WeakSet[LlamaContext]" = weakref.WeakSet()

    def close(self) -> None:
        # Always free child contexts before freeing PBModel* to prevent use-after-free!
        for ctx in list(getattr(self, "_live_contexts", ())):
            try:
                ctx.close()
            except Exception:
                pass
        if getattr(self, "handle", None):
            self.lib.pb_free_model(self.handle)
            self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def tokenize(self, text: str, add_special: bool = True, parse_special: bool = True) -> List[int]:
        raw = text.encode("utf-8")
        cap = max(64, len(raw) + 16)
        buf = (ctypes.c_int32 * cap)()
        n = self.lib.pb_tokenize(
            self.handle, raw, len(raw), buf, cap, 1 if add_special else 0, 1 if parse_special else 0
        )
        if n < 0:
            cap = -n + 16
            buf = (ctypes.c_int32 * cap)()
            n = self.lib.pb_tokenize(
                self.handle, raw, len(raw), buf, cap, 1 if add_special else 0, 1 if parse_special else 0
            )
        if n < 0:
            raise RuntimeError(f"llama_tokenize failed with code {n}")
        return [int(buf[i]) for i in range(n)]

    def detokenize(self, tokens: Sequence[int], remove_special: bool = True, unparse_special: bool = False) -> str:
        if not tokens:
            return ""
        arr = np.asarray(tokens, dtype=np.int32)
        cap = max(256, len(arr) * 16)
        buf = ctypes.create_string_buffer(cap)
        n = self.lib.pb_detokenize(
            self.handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(arr),
            buf,
            cap,
            1 if remove_special else 0,
            1 if unparse_special else 0,
        )
        if n < 0:
            cap = -n + 64
            buf = ctypes.create_string_buffer(cap)
            n = self.lib.pb_detokenize(
                self.handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(arr),
                buf,
                cap,
                1 if remove_special else 0,
                1 if unparse_special else 0,
            )
        return buf.raw[: max(0, n)].decode("utf-8", errors="replace")

    def is_eog(self, token: int) -> bool:
        return self.lib.pb_is_eog(self.handle, int(token)) != 0

    def chat_template(self) -> str:
        buf = ctypes.create_string_buffer(65536)
        n = self.lib.pb_get_chat_template(self.handle, buf, len(buf))
        if n <= 0:
            return ""
        return buf.value.decode("utf-8", errors="replace")

    def create_context(
        self,
        n_ctx: int = 2048,
        n_batch: int = 2048,
        n_ubatch: int = 512,
        n_threads: int = 8,
        flash_attn: int = 1,
        kv_type_k: int = -1,
        kv_type_v: int = -1,
        swa_full: bool = False,
    ) -> "LlamaContext":
        return LlamaContext(
            self,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_ubatch=n_ubatch,
            n_threads=n_threads,
            flash_attn=flash_attn,
            kv_type_k=kv_type_k,
            kv_type_v=kv_type_v,
            swa_full=swa_full,
        )


class LlamaContext:
    """Managed llama_context with exact CUDA KV cache telemetry and fast C++ decode."""

    def __init__(
        self,
        model: LlamaModel,
        n_ctx: int = 2048,
        n_batch: int = 2048,
        n_ubatch: int = 512,
        n_threads: int = 8,
        flash_attn: int = 1,
        kv_type_k: int = -1,
        kv_type_v: int = -1,
        swa_full: bool = False,
    ) -> None:
        self.model = model
        self.lib = model.lib
        self.handle = self.lib.pb_create_context(
            model.handle,
            int(n_ctx),
            int(n_batch),
            int(n_ubatch),
            int(n_threads),
            int(flash_attn),
            int(kv_type_k),
            int(kv_type_v),
            1 if swa_full else 0,
        )
        if not self.handle:
            raise RuntimeError(f"Failed to create llama_context (n_ctx={n_ctx})")
        model._live_contexts.add(self)
        self.n_ctx = int(self.lib.pb_get_ctx_n_ctx(self.handle))
        self.cuda_kv_mib = float(self.lib.pb_get_cuda_kv_mib(self.handle))
        self.cpu_kv_mib = float(self.lib.pb_get_cpu_kv_mib(self.handle))

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.pb_free_context(self.handle)
            self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def init_log(self) -> str:
        buf = ctypes.create_string_buffer(32768)
        n = self.lib.pb_get_ctx_init_log(self.handle, buf, len(buf))
        return buf.raw[: max(0, n)].decode("utf-8", errors="replace")

    def clear_kv(self) -> None:
        self.lib.pb_clear_kv(self.handle)

    def prefill_tokens(
        self,
        tokens: Sequence[int],
        pos_start: int = 0,
        need_last_logits: bool = True,
    ) -> float:
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        out_ms = ctypes.c_double(0.0)
        rc = self.lib.pb_prefill_tokens(
            self.handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(arr),
            int(pos_start),
            1 if need_last_logits else 0,
            ctypes.byref(out_ms),
        )
        if rc != 0:
            raise RuntimeError(f"pb_prefill_tokens failed with rc={rc} (len={len(arr)}, pos={pos_start}, n_ctx={self.n_ctx})")
        return float(out_ms.value)

    def prefill_embd(
        self,
        embd: np.ndarray,
        pos_start: int = 0,
        need_last_logits: bool = False,
    ) -> float:
        arr = np.ascontiguousarray(embd, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.model.info.n_embd:
            raise ValueError(f"Expected embd shape [N, {self.model.info.n_embd}], got {arr.shape}")
        out_ms = ctypes.c_double(0.0)
        rc = self.lib.pb_prefill_embd(
            self.handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            arr.shape[0],
            arr.shape[1],
            int(pos_start),
            1 if need_last_logits else 0,
            ctypes.byref(out_ms),
        )
        if rc != 0:
            raise RuntimeError(f"pb_prefill_embd failed with rc={rc} (rows={arr.shape[0]}, pos={pos_start})")
        return float(out_ms.value)

    def get_last_logits(self) -> np.ndarray:
        out = np.empty(self.model.info.n_vocab, dtype=np.float32)
        n = self.lib.pb_get_last_logits(
            self.handle,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(out),
        )
        if n <= 0:
            raise RuntimeError("pb_get_last_logits returned no logits")
        return out[:n]

    def set_embeddings_mode(self, enabled: bool) -> None:
        self.lib.pb_set_embeddings_mode(self.handle, 1 if enabled else 0)

    def extract_last_embedding(self, tokens: Sequence[int]) -> np.ndarray:
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        out = np.empty(self.model.info.n_embd, dtype=np.float32)
        n = self.lib.pb_extract_last_embedding(
            self.handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(arr),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(out),
        )
        if n <= 0:
            raise RuntimeError(f"pb_extract_last_embedding failed with rc={n}")
        return out[:n]

    def decode_loop(
        self,
        pos_start: int,
        max_new_tokens: int = 128,
        forced_tokens: Optional[Sequence[int]] = None,
        temp: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: int = 42,
        stop_on_eog: bool = True,
    ) -> Tuple[List[int], float]:
        out_arr = np.empty(max_new_tokens, dtype=np.int32)
        n_gen = ctypes.c_int32(0)
        dec_ms = ctypes.c_double(0.0)

        if forced_tokens is not None and len(forced_tokens) > 0:
            f_arr = np.ascontiguousarray(forced_tokens, dtype=np.int32)
            f_ptr = f_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            f_len = len(f_arr)
        else:
            f_arr = None
            f_ptr = ctypes.POINTER(ctypes.c_int32)()
            f_len = 0

        rc = self.lib.pb_decode_loop(
            self.handle,
            int(pos_start),
            int(max_new_tokens),
            f_ptr,
            int(f_len),
            float(temp),
            int(top_k),
            float(top_p),
            int(seed),
            1 if stop_on_eog else 0,
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(n_gen),
            ctypes.byref(dec_ms),
        )
        if rc != 0:
            raise RuntimeError(f"pb_decode_loop failed with rc={rc}")
        return [int(x) for x in out_arr[: n_gen.value]], float(dec_ms.value)
