import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import knowledge
import lessons
import train


class LessonTests(unittest.TestCase):
    def test_fact_edits(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(lessons, 'FACT_FILE', Path(tmp)/'facts.txt'):
            lessons.FACT_FILE.write_text('Original fact.')
            old = lessons.fact_library()['version']
            before = lessons.questions()
            saved = lessons.save_facts(dict(text='Jo owns a kite.\r\nJo lives nearby.', version=old))
            self.assertEqual(lessons.FACT_FILE.read_text(), 'Jo owns a kite.\nJo lives nearby.')
            self.assertIn('Jo lives nearby.', lessons.reading('facts'))
            self.assertIn('Jo owns a kite.', lessons.reading('reading'))
            self.assertEqual(lessons.questions(), before)
            with self.assertRaises(ValueError):
                lessons.save_facts(dict(text='Stale edit.', version=old))
            self.assertEqual(lessons.fact_library(), saved)

    def test_full_course(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(train, 'evaluate'):
            files = {}
            parent = ''
            with patch.object(train, 'checkpoints', return_value=files):
                for index, lesson in enumerate(lessons.TITLES, 1):
                    options = dict(train.BASE, lesson=lesson, parent=parent, steps=5, batch=2)
                    if not parent:
                        options['version'] = '0.2'
                    folder = train.prepare(options, Path(directory))
                    train.train(folder)
                    path = folder / f'{index*5:04}.pt'
                    parent = folder.name + '/' + path.name
                    files[parent] = path
                    saved = torch.load(path, weights_only=True)
                    config = saved['config']
                    self.assertEqual((config['version'], config['embedding_dim'], config['num_heads'],
                                      config['num_layers']), ('0.2', 128, 4, 4))
                    self.assertTrue(all(t.isfinite().all() for t in saved['weights'].values()))
                tests = knowledge.pairs(knowledge.test_set(folder)['text'])
                training = knowledge.pairs((folder / 'corpus.txt').read_text())
                self.assertFalse({q for q, _ in training} & {q for q, _ in tests})
                self.assertEqual(len(tests), len(knowledge.pairs(knowledge.library()['testing']['text']))+len(lessons.EXTRA_QUESTIONS))
                self.assertEqual(len(knowledge.answers(path, tests[:1])), 1)
                with self.assertRaises(ValueError):
                    train.prepare(dict(options, parent=parent, version='0.1'), Path(directory))

    def test_original_default(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(train, 'evaluate'):
            folder = train.prepare(dict(train.BASE, steps=1), Path(directory))
            train.train(folder)
            config = torch.load(folder / '0001.pt', weights_only=True)['config']
            self.assertEqual(config['version'], '0.1')
