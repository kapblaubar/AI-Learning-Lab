import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab_reports as reports


class ReportTests(unittest.TestCase):
    def test_trash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.multiple(reports, ROOT=root, STORE=root/'reports', TRASH=root/'trash'):
                for key, parent in [('base', ''), ('child', 'base/0001.pt')]:
                    folder = root / 'checkpoints' / key
                    folder.mkdir(parents=True)
                    (folder / '0001.pt').write_bytes(b'weights')
                    (folder / 'settings.json').write_text(json.dumps(dict(parent=parent)))
                with self.assertRaises(ValueError):
                    reports.move('run', 'base')
                with self.assertRaises(ValueError):
                    reports.move('run', '../checkpoints/child')
                reports.move('run', 'child')
                self.assertNotIn('child', reports.entries('run'))
                with self.assertRaises(ValueError):
                    reports.move('run', 'base')
                reports.move('run', 'child', True)
                self.assertEqual((folder / '0001.pt').read_bytes(), b'weights')
                for kind in ['report', 'poem']:
                    path = reports.storage(kind) / 'test.json'
                    path.parent.mkdir()
                    path.write_text('{}')
                    reports.move(kind, path.name)
                    self.assertFalse(path.exists())
                    reports.move(kind, path.name, True)
                    self.assertEqual(path.read_text(), '{}')
