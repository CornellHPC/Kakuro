"""Check that staging preserves shared inputs, reassembles in order and cleans up on failure."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock, patch

import launch_trsv


class StageInputTest(TestCase):
    def test_small_and_empty_pass_through(self):
        with TemporaryDirectory() as tmp, patch.object(launch_trsv, "STAGE_LIMIT", 10):
            for length in (0, 10):
                path = Path(tmp) / str(length)
                path.write_bytes(bytes(length))
                sink = Mock()
                self.assertIsNone(launch_trsv.stage_big(sink, path))
                sink.stage.assert_called_once_with(str(path))

    def test_shared_source_and_failed_upload(self):
        with TemporaryDirectory() as tmp, patch.object(launch_trsv, "STAGE_LIMIT", 10):
            root = Path(tmp)
            source = root / "shared"
            source.mkdir()
            path = source / "graph 'x'.npz"
            content = bytes(range(24))
            path.write_bytes(content)
            sibling = source / (path.name + ".part.aa")
            sibling.write_bytes(b"another user's input")
            for fail in (True, False):
                worker = root / str(fail)
                worker.mkdir()
                sizes, locations = [], []

                def upload(name):
                    part = Path(name)
                    self.assertNotEqual(part.parent, source)
                    self.assertEqual(list(part.parent.iterdir()), [part])
                    locations.append(part.parent)
                    sizes.append(part.stat().st_size)
                    if fail and len(sizes) == 2:
                        raise OSError("injected staging failure")
                    shutil.copyfile(part, worker / part.name)

                sink = Mock(stage=upload)
                if fail:
                    with self.assertRaisesRegex(OSError, "injected"):
                        launch_trsv.stage_big(sink, path)
                else:
                    command = launch_trsv.stage_big(sink, path)
                    subprocess.run(["sh", "-ec", command], cwd=worker, check=True)
                    self.assertEqual((worker / path.name).read_bytes(), content)
                    self.assertEqual(list(worker.iterdir()), [worker / path.name])
                    self.assertEqual(sizes, [10, 10, 4])
                self.assertTrue(all(not p.exists() for p in locations))
                self.assertEqual(path.read_bytes(), content)
                self.assertEqual(sibling.read_bytes(), b"another user's input")
                self.assertEqual(set(source.iterdir()), {sibling, path})


if __name__ == "__main__":
    main()
