import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import corrections
import train


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        directory = self.root / 'checkpoints' / 'start'
        directory.mkdir(parents=True)
        (directory/'0001.pt').touch()
        train.publish(directory/'settings.json', dict(name='First', parent='', answer_only=True, rate=.001))
        (directory/'corpus.txt').write_text('Q: Who served?\nA: Din.\n\nQ: What was delivered?\nA: Water.')
        (directory/'tests.txt').write_text('Q: Where did Din serve?\nA: India.\n\nQ: What did he carry?\nA: Water.')
        (directory/'review.txt').write_text('Din served in India.')
        self.body = dict(checkpoint='start/0001.pt', question='Where did Din serve?',
                         expected='India.', variants='Where was Din stationed?')
        override = patch.object(train, 'ROOT', self.root)
        override.start()
        self.addCleanup(override.stop)

    def test_fact_is_distinct_from_practice(self):
        d = corrections.diagnose(self.body['checkpoint'], self.body['question'])
        self.assertEqual(d['expected'], 'India.')
        self.assertFalse(d['practiced'])
        self.assertIn('Din served in India.', [row['text'] for row in d['evidence']])
        d = corrections.diagnose(self.body['checkpoint'], 'Who served?')
        self.assertEqual(d['practiced'][0]['answer'], 'Din.')

    def test_holdout_and_review(self):
        run = corrections.prepare_branch(self.body, self.root/'checkpoints')
        corpus = (run/'corpus.txt').read_text()
        self.assertIn('What was delivered?', corpus)
        self.assertIn(self.body['variants'], corpus)
        self.assertNotIn(self.body['question'], corpus)
        self.assertIn(self.body['question'], (run/'tests.txt').read_text())

    def test_reject_test_leakage_and_inconsistent_answer(self):
        for change in [dict(variants='WHERE did Din serve!'), dict(variants='What did he carry?'),
                       dict(expected='Elsewhere.'), dict(variants='')]:
            with self.assertRaises(ValueError):
                corrections.prepare_branch(dict(self.body, **change), self.root/'checkpoints')

    def test_custom_settings_and_no_review(self):
        config = dict(steps=15, interval=5, rate=.00005, batch=2, review=0, sources=[])
        run = corrections.prepare_branch(dict(self.body, config=config), self.root/'checkpoints')
        settings = corrections.lab_reports.read(run/'settings.json')
        for field in ('steps', 'interval', 'rate', 'batch'):
            self.assertEqual(config[field], settings[field])
        self.assertNotIn('What was delivered?', (run/'corpus.txt').read_text())
        self.assertEqual(settings['correction']['review'], 0)

    def test_selected_materials_and_limits(self):
        (self.root/'data').mkdir()
        (self.root/'data/if.txt').write_text('A line of poetry.\n'*10)
        config = dict(review=1, sources=['start'], poems=['if.txt'])
        run = corrections.prepare_branch(dict(self.body, config=config), self.root/'checkpoints')
        settings = corrections.lab_reports.read(run/'settings.json')
        self.assertEqual(settings['correction']['review'], 1)
        self.assertEqual((run/'review.txt').read_text(), (self.root/'data/if.txt').read_text())
        for change in (dict(review=-1), dict(sources=[]), dict(poems=['other.txt']), dict(batch=0)):
            with self.assertRaises(ValueError):
                corrections.prepare_branch(dict(self.body, config=dict(config, **change)), self.root/'checkpoints')

    def test_changes_and_recommendation(self):
        def row(step, hits, poetry):
            answers = [dict(question=q, expected='ok', answer='ok' if q in hits else 'miss',
                            correct=q in hits) for q in 'abcd']
            return dict(step=step, answers=answers, test=len(hits),
                        **{'if.txt': poetry, 'gunga_din.txt': poetry})
        report = dict(parent='start/0001.pt', rows=[
            row(1, 'ab', 100), row(2, 'ac', 90), row(3, 'abc', 50)])
        data = corrections.before_after(report, 'c')
        self.assertEqual(data['best'], 2)
        self.assertEqual({k: v[0]['question'] for k, v in data['rows'][1]['groups'].items()},
                         dict(learned='c', retained='a', forgotten='b', missed='d'))
        self.assertIsNone(corrections.before_after(report, 'd')['best'])
        report['rows'].pop(0)
        self.assertIn('unavailable', corrections.before_after(report, 'c'))
