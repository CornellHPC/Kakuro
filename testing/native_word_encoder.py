"""Python binding for the native SpMV word encoder."""
import ctypes
from pathlib import Path

import numpy as np


class NativeEncoder:
    def __init__(self, library):
        lib = ctypes.CDLL(str(Path(library).resolve()))
        self.lib = lib
        self.encode = lib.format_strip
        ptr = ctypes.c_void_p
        num = ctypes.c_int
        self.encode.argtypes = [
            ptr, ctypes.c_int64, ctypes.c_int64, ptr, ptr, num, num, num, num,
            num, num, num, ptr, ptr,
        ]
        self.encode.restype = ctypes.c_int

    def __call__(self, csr, target, transpose, geometry, _budget):
        if csr.nnz >= 2**31 or max(csr.shape) >= 2**31:
            raise ValueError("native band encoder requires int32 sparse indices")
        if (target.ndim != 2 or target.shape[0] != geometry.words + 1
                or target.dtype != np.uint32 or not target.flags.writeable
                or any(x <= 0 or x % target.itemsize for x in target.strides)):
            raise ValueError("native band encoder requires writable uint32 word planes")
        block = csr if transpose else csr.tocsc()
        indptr = np.ascontiguousarray(block.indptr, dtype=np.int32)
        indices = np.ascontiguousarray(block.indices, dtype=np.int32)
        n_pes = target.shape[1]
        previous_x = np.zeros(n_pes, np.int32)
        counts = np.zeros(n_pes, np.int32)
        word_stride, pe_stride = (stride // target.itemsize for stride in target.strides)
        error = self.encode(
            target.ctypes.data, word_stride, pe_stride, indptr.ctypes.data,
            indices.ctypes.data, len(indptr)-1, int(transpose), geometry.bits,
            geometry.r if transpose else geometry.c, n_pes, geometry.max_nnz,
            geometry.words, previous_x.ctypes.data, counts.ctypes.data,
        )
        if error:
            raise RuntimeError(f"native packed strip could not encode the PE band (status {error})")

    def column_decoder(self):
        """Bind on demand so older encoder libraries still work in existing modes."""
        decode = self.lib.decode_columns
        ptr = ctypes.c_void_p
        decode.argtypes = [ptr, ctypes.c_int, ptr, ptr, ctypes.c_int64, ctypes.c_int, ptr]
        decode.restype = ctypes.c_int

        def columns(row_ptr, gaps, excess, cols):
            indices = np.empty(len(gaps), dtype=np.int32)
            status = decode(row_ptr.ctypes.data, len(row_ptr) - 1, gaps.ctypes.data,
                            excess.ctypes.data, len(excess), cols, indices.ctypes.data)
            if status:
                raise ValueError(f"Invalid column gaps or excess count in staged CSR (status {status})")
            return indices

        return columns
