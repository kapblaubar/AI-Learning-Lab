import json
from functools import partial
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import knowledge
import qa_suites
import train


class SuiteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for module in (knowledge, train):
            override = patch.object(module, 'ROOT', self.root)
            override.start()
            self.addCleanup(override.stop)
        self.record = dict(name='History', training='Q: Where was Din stationed?\nA: India.',
                           testing='Q: Where did Din serve?\nA: India.')

    def test_separate_sets_and_legacy_visibility(self):
        legacy = qa_suites.save(self.record)
        for kind in ('training', 'testing'):
            record = qa_suites.save(dict(self.record, kind=kind))
            self.assertEqual(bool(record['training']), kind == 'training')
            self.assertEqual(bool(record['testing']), kind == 'testing')
            versions = qa_suites.command(dict(action='list', kind=kind))
            self.assertEqual({v['version'] for v in versions}, {legacy['version'], record['version']})
            with self.assertRaises(ValueError):
                qa_suites.save(dict(name='Empty', kind=kind))

    def test_training_without_regression_questions(self):
        record = qa_suites.save(dict(name='History', kind='training', training=self.record['training']))
        root = self.root/'checkpoints'
        options = dict(train.BASE, steps=1, batch=1, interval=1)
        parent = train.prepare(options, root, materials=[dict(
            title='Sample', group='Lab', version='1', text='An example. ' * 20)])
        with patch.object(train, 'evaluate'):
            train.train(parent)
        with self.assertRaisesRegex(ValueError, 'Train on text first'):
            qa_suites.prepare(dict(version=record['version'], options=options,
                                   checkpoint=parent.name+'/0000.pt'))
        with patch.object(train, 'prepare', partial(train.prepare, root=root)):
            run = qa_suites.prepare(dict(version=record['version'], options=options,
                                         checkpoint=parent.name+'/0001.pt'))
        self.assertFalse((run/'tests.txt').exists())
        self.assertEqual((run/'corpus.txt').read_text(), record['training'])
        with patch.object(qa_suites, 'compare') as compare, patch.object(train, 'evaluate') as evaluate:
            train.train(run)
            compare.assert_not_called()
            evaluate.assert_not_called()
        self.assertEqual(json.loads((run/'status.json').read_text())['status'], 'Complete')
        self.assertTrue((run/'0002.pt').exists())

    def test_versions_and_test_only(self):
        first = qa_suites.save(self.record)
        second = qa_suites.save(dict(self.record, training='', testing='Q: Who?\nA: Din.'))
        self.assertEqual(qa_suites.load(first['version']), first)
        self.assertEqual(len(qa_suites.command(dict(action='list'))), 2)
        with self.assertRaises(ValueError):
            qa_suites.prepare(dict(version=second['version']))

    def test_repeat_practice_pair_as_recall_check(self):
        saved = qa_suites.save(dict(self.record, testing=self.record['training']))
        self.assertEqual(saved['training'], saved['testing'])
        with self.assertRaises(ValueError):
            qa_suites.save(dict(self.record, testing=self.record['testing'] * 2))

    def test_reject_conflict_and_bad_input(self):
        for text in ('', 'Q: WHERE WAS DIN STATIONED!\nA: Paris.', 'Q: Unknown?'):
            with self.assertRaises(ValueError):
                qa_suites.save(dict(self.record, testing=text))
        with self.assertRaises(ValueError):
            qa_suites.load('../testing')

    def test_persist_all_four_outcomes(self):
        folder = self.root/'checkpoints'/'example'
        folder.mkdir(parents=True)
        for step in (1, 2):
            (folder/f'{step}.pt').touch()
        tests = ''.join(f'Q: Question {i}?\nA: Yes.\n' for i in range(4))
        version = qa_suites.save(dict(self.record, testing=tests))['version']

        def answers(path, pairs):
            flags = [True, True, False, False] if path.stem == '1' else [True, False, True, False]
            return [dict(correct=flag, answer='Yes.' if flag else 'No.') for flag in flags]

        with patch.object(knowledge, 'answers', answers):
            result = qa_suites.compare(version, 'example/2.pt', 'example/1.pt')
        self.assertEqual(result['prior'], result['correct'])
        self.assertEqual([r['outcome'] for r in result['rows']],
                         ['Retained', 'Regressed', 'Improved', 'Still incorrect'])
        self.assertEqual(qa_suites.command(dict(action='report', id=result['id'])), result)
        self.assertEqual(len(qa_suites.command(dict(action='open', version=version))['reports']), 1)
