import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools import download_assets as assets

class ResourceTests(unittest.TestCase):
    def test_install_and_replace(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / 'inputs'
            source.mkdir()
            (source / 'file').write_bytes(b'checkpoint')
            entry = dict(path='file', size=10, sha256=hashlib.sha256(b'checkpoint').hexdigest(), url=None)
            with patch.object(assets, 'ROOT', base / 'output'):
                assets.install(entry, [source])
                assets.install(entry, [], check=True)
                (base / 'output/file').write_bytes(b'changed')
                with self.assertRaises(RuntimeError):
                    assets.install(entry, [source])
                assets.install(entry, [source], force=True)
                self.assertTrue(assets.valid(base / 'output/file', entry))

    def test_reject_parent_path(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(assets, 'ROOT', Path(folder)):
                with self.assertRaises(ValueError):
                    assets.install(dict(path='../outside'), [])

    def test_missing_resource(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(assets, 'ROOT', Path(folder)):
                with self.assertRaises(RuntimeError):
                    assets.install(dict(path='missing', size=1, sha256='x', url=None), [], check=True)

if __name__ == '__main__':
    unittest.main()
