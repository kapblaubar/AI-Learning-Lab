import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import knowledge
import train


class KnowledgeTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(knowledge.pairs('Q: Hi?\nA: Yes, indeed.'), [('Q: Hi?\nA: ', 'Yes, indeed.')])
        for text in ['', 'Q: Hi?', 'A: Yes', 'Q: Hi?\nA: é', 'Q: Hi?\nA: ' + 'a'*119,
                     'Q: Hi?\nA: Hi\nQ: hi?\nA: Hello']:
            with self.assertRaises(ValueError):
                knowledge.pairs(text)

    def test_library(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(knowledge, 'ROOT', Path(tmp)):
            for key in knowledge.FILES:
                (Path(tmp) / (key + '.txt')).write_text(f'Q: {key}?\nA: Yes.')
            version = knowledge.library()['training']['version']
            body = dict(action='save', key='training', version=version, text='Q: Testing?\nA: No.')
            with self.assertRaises(ValueError):
                knowledge.command(body, {})
            body['text'] = 'Q: Hello?\nA: Hi.'
            result = knowledge.command(body, {})
            with self.assertRaises(ValueError):
                knowledge.command(body, {})
            self.assertEqual(knowledge.training_snapshot(result['info']['version'])[0], body['text']+'\n\n')

    def test_nested_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = {}
            for i in (1, 2):
                folder = Path(tmp) / str(i)
                folder.mkdir()
                files[str(i)] = folder / '6500.pt'
                meta = dict(name='Example' + ' · step 4500 · KL20261218-090529' * i,
                            parent='original/4500.pt', answer_only=True, rate=.001)
                (folder / 'settings.json').write_text(json.dumps(meta))
            runs = train.run_catalog(files)
            self.assertEqual(runs['2']['base'], 'Example')
            self.assertEqual(runs['2']['name'], 'Example · step 4500 · KL20261218-090529 · LR 0.001 (2)')

    def test_branch(self):
        data = knowledge.library()
        snapshot = knowledge.training_snapshot(data['training']['version'])
        groups = knowledge.validate(data)
        self.assertTrue(all(q not in snapshot[0] for q, _ in groups['testing']))
        parent = list(train.checkpoints())[-1]
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, 'evaluate'):
            options = dict(parent=parent, steps=2, rate=.001, batch=8, interval=500)
            run = train.prepare(options, Path(tmp), qa=snapshot)
            settings = json.loads((run / 'settings.json').read_text())
            title = train.run_catalog(train.checkpoints())[parent.split('/')[0]]['base']
            self.assertEqual(settings['name'], f'{title} · step {int(Path(parent).stem)} · KL{snapshot[1]}')
            self.assertEqual(settings['texts'], ['Knowledge Lab'])
            train.train(run)
            status = json.loads((run / 'status.json').read_text())
            self.assertEqual(status['status'], 'Complete')
            result = knowledge.answers(run / f"{status['step']:04}.pt", groups['testing'][:1])
            self.assertEqual(result[0]['question'], groups['testing'][0][0][3:-4])


if __name__ == '__main__':
    unittest.main()
