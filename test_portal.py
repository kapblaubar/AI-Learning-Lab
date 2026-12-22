import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab_reports
import main
import portal
import train


class PortalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/"data").symlink_to(train.ROOT/"data")
        for module, key, path in [
            (train, 'ROOT', self.root), (lab_reports, 'ROOT', self.root),
            (lab_reports, 'STORE', self.root/'reports'), (lab_reports, 'TRASH', self.root/'trash'),
            (portal, 'DOCUMENTS', self.root/'knowledge'/'documents')
        ]:
            override = patch.object(module, key, path)
            override.start()
            self.addCleanup(override.stop)
        self.addCleanup(portal.pending.clear)
        for key, parent in [('one',''),('two','one/0001.pt'),('three','two/0002.pt'),('other','')]:
            folder = self.root/'checkpoints'/key
            folder.mkdir(parents=True)
            train.publish(folder/'settings.json', dict(name=key, parent=parent))
            for step in range(3):
                (folder/f'{step:04}.pt').write_bytes(b'weights')
        for kind in ['poem','report']:
            folder = lab_reports.storage(kind)
            folder.mkdir()
            for key in ['one','other']:
                train.publish(folder/(key+'.json'),dict(run=key,checkpoint=key+'/0000.pt'))

    def preview(self, mode):
        return portal.manage(dict(action='preview',key='one',mode=mode))['token']

    def delete(self, mode, token):
        portal.manage(dict(action='delete',key='one',mode=mode,token=token))

    def test_branch_preserves_library_and_unrelated_files(self):
        doc = portal.save_document(dict(id='',title='Study',group='Articles',text='A sentence.'))
        self.delete('branch',self.preview('branch'))
        self.assertEqual(set(lab_reports.entries('run')),{'other'})
        for kind in ['poem','report']:
            self.assertEqual(set(lab_reports.entries(kind)),{'other.json'})
        self.assertIn(doc['id'],portal.documents())

    def test_single_preserves_children(self):
        self.delete('model',self.preview('model'))
        self.assertEqual(set(lab_reports.entries('run')),{'other','two','three'})

    def test_trim_preserves_parent_and_last(self):
        self.delete('trim',self.preview('trim'))
        self.assertEqual([p for p in train.checkpoints() if p.startswith('one/')],['one/0001.pt','one/0002.pt'])
        self.assertIn('one.json',lab_reports.entries('report'))

    def test_trim_branch_keeps_models_branch_points_and_unrelated_steps(self):
        preview = portal.manage(dict(action='preview', key='one', mode='trim_branch'))
        self.assertEqual(preview['steps'], 5)
        self.assertEqual(len(preview['trimmed']), 3)
        self.delete('trim_branch', preview['token'])
        self.assertEqual(set(train.checkpoints()), {
            'one/0001.pt', 'one/0002.pt', 'two/0002.pt', 'three/0002.pt',
            'other/0000.pt', 'other/0001.pt', 'other/0002.pt'})
        self.assertIn('one.json', lab_reports.entries('report'))

    def test_confirmation_and_changed_plan(self):
        token = self.preview('branch')
        with self.assertRaises(ValueError):
            self.delete('model',token)
        token = self.preview('branch')
        (self.root/'checkpoints'/'two'/'0003.pt').touch()
        with self.assertRaises(ValueError):
            self.delete('branch',token)
        with self.assertRaises(ValueError):
            portal.plan('../knowledge','model')
        self.assertEqual(len(train.checkpoints()),13)

    def test_snapshot_and_stale_edit(self):
        item = dict(id='',title='Article',group='News',text='Text. '*50)
        key = portal.save_document(item)['id']
        version = portal.documents()[key]['version']
        chosen = portal.snapshot({key:version})
        folder = train.prepare(dict(train.BASE, texts=[]), self.root/'checkpoints', materials=chosen)
        portal.save_document(dict(item,id=key,version=version,text='Edited.'))
        with self.assertRaises(ValueError):
            portal.snapshot({key:version})
        self.assertEqual((folder/'corpus.txt').read_text(),item['text'])

    def test_busy_server_blocks_removal(self):
        with patch.object(main,'worker') as worker:
            worker.poll.return_value=None
            handler=object.__new__(main.Playground)
            import io
            handler.headers={'Content-Length':'19','Content-Type':'application/json',
                             'Origin':next(iter(main.ALLOWED_ORIGINS))}
            handler.rfile=io.BytesIO(b'{"action":"delete"}')
            handler.path='/map-data'
            with patch.object(handler,'reply') as reply:
                handler.do_POST()
                self.assertIn('Wait for training',reply.call_args.args[0]['error'])
