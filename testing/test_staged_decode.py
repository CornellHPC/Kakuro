"""Compare the reference and native decoders, including malformed frame rejection."""
import argparse
import struct
import zlib

import numpy as np
from scipy import sparse

from native_word_encoder import NativeEncoder
from stage_binary_csr import decode, encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    native = NativeEncoder(parser.parse_args().library).column_decoder()
    rng = np.random.default_rng(21)
    for width in (1, 254, 255, 256, 4096, 70000):
        for rows in (1, 6, 63):
            matrix = sparse.random(rows, width, density=min(0.1, 8 / width),
                                   format="csr", random_state=rng, dtype=np.float64)
            matrix.data[:] = 1
            for selected in (matrix, sparse.csr_matrix(matrix.shape)):
                frame = encode(selected, 1)
                for decoder in (None, native):
                    got = decode(frame, rows, width, selected.nnz, decoder)
                    np.testing.assert_array_equal(got.indices, selected.indices)
                    np.testing.assert_array_equal(got.indptr, selected.indptr)
    for payload, nnz in ((bytes([255]), 1), (bytes([1]) + struct.pack("<I", 9), 1),
                         (bytes([255]) + struct.pack("<I", 0xffffffff), 1),
                         (bytes([100, 200]), 2)):
        frame = zlib.compress(struct.pack("<I", nnz) + payload)
        for decoder in (None, native):
            try:
                decode(frame, 1, 300, nnz, decoder)
            except ValueError:
                continue
            raise AssertionError("invalid frame accepted")
    print("PASS reference and native CSR reconstruction, empty rows, escapes and corrupt frames")


if __name__ == "__main__":
    main()
