"""Check that batch publication preserves file contents and commits only complete requests."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from product_output import file_digest, product_writer


class ProductOutputTest(unittest.TestCase):
    def test_canonical_bytes_and_digest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = (np.arange(35, dtype=np.float32).reshape(5, 7) - 17)[:, ::2]
            values[2] = 0
            output = root / "output.npy"
            oracle = root / "reference.npy"
            np.save(oracle, np.ascontiguousarray(values), allow_pickle=False)
            messages = io.StringIO()
            with redirect_stdout(messages), product_writer(output, values.shape, "up") as write:
                for first in range(0, len(values), 2):
                    write(first, values[first:first + 2])
                    self.assertFalse(output.exists())
            record = json.loads(messages.getvalue().removeprefix("PRODUCT_FILE "))
            self.assertEqual(output.read_bytes(), oracle.read_bytes())
            self.assertEqual(record["sha256"], file_digest(oracle))
            self.assertEqual(record["bytes"], oracle.stat().st_size)

    def test_interrupted_or_invalid_batch_preserves_last_output(self):
        row = np.ones((1, 2), dtype=np.float32)
        invalid = [(0, row), (1, row.astype(np.float64)), (1, row[:, :1]),
                   (1, np.vstack((row, row))), (1, row[:0])]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "products.npy"
            path.write_bytes(b"previous output")
            for item in [*invalid, "missing", "interrupted"]:
                with self.subTest(case=str(item)), self.assertRaises((ValueError, RuntimeError)):
                    with product_writer(path, (2, 2), "gv") as write:
                        write(0, row)
                        if isinstance(item, tuple):
                            write(*item)
                        elif item == "interrupted":
                            raise RuntimeError("producer failed")
                self.assertEqual(path.read_bytes(), b"previous output")
                self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
