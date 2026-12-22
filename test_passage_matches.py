import tempfile
import unittest
from pathlib import Path

from passage_matches import match_passages


class PassageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.files = {}
        self.runs = {}
        for name in ('parent', 'child', 'other'):
            path = self.root / name
            path.mkdir()
            self.files[name+'/1.pt'] = path/'1.pt'
            self.runs[name] = dict(name=name, parent='')
        self.runs['child'].update(parent='parent/1.pt', lesson='answers')

    def search(self, prompt, output):
        return match_passages('child/1.pt', prompt, output, self.files, self.runs,
                              {'If—': 'If you can keep your head when'})

    def test_shared_passage_and_gap(self):
        phrase = 'Where is the pen?'
        (self.root/'parent/corpus.txt').write_text('If you can keep your head when')
        (self.root/'child/corpus.txt').write_text(phrase)
        (self.root/'child/review.txt').write_text(phrase*2)
        (self.root/'other/corpus.txt').write_text(phrase)
        result = self.search('If you can keep', ' your head went '+phrase)
        first, second = result['spans']
        self.assertEqual(first['poems'], ['If—'])
        self.assertEqual((first['start'], first['end'], second['start']), (-15, 12, 16))
        self.assertEqual([hit['count'] for hit in second['hits']], [1, 2])
        self.assertEqual(result['searched'], 3)

    def test_prompt_only_and_missing_files(self):
        (self.root/'parent/corpus.txt').write_text('If you can keep')
        result = self.search('If you can keep', '!')
        self.assertFalse(result['spans'])
        self.assertEqual(len(result['missing']), 2)
