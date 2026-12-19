import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import report_pdf as pdf


class ExportTests(unittest.TestCase):
    def test_coverage_is_per_run_and_step(self):
        files = {p: Path(p) for p in ('a/0000.pt','a/0100.pt','b/0100.pt')}
        reports = [dict(run='a', rows=[dict(step=0)])]
        self.assertEqual(pdf.missing_runs(files,reports), ['a','b'])
        reports.append(dict(run='a', rows=[dict(step=100)]))
        self.assertEqual(pdf.missing_runs(files,reports), ['b'])

    def test_long_answers(self):
        answer = 'A  test ' + 'X'*120
        lines = pdf.wrap(answer,8,90)
        self.assertEqual(''.join(lines),answer)
        self.assertTrue(all(pdf.pdfmetrics.stringWidth(x,'Body',8)<=90 for x in lines))

    def test_all_reports_render_without_overwriting_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'all.pdf'
            answer = dict(question='What?', expected='A.', answer='X'*120, correct=False)
            row = {'step': 0, 'test': 0, 'train': None, 'if.txt': 0, 'gunga_din.txt': 1,
                   'answers': [answer]*32}
            report = dict(rows=[row], run='example', date='2026-12-18T10:00:00', name='Demo',
                          rate=None, parent='', overlap=0, testVersion='v', poemVersion='p',
                          trainCount=0,testCount=32,history=[[i,1.1] for i in range(300)])
            with patch.multiple(pdf, OUTPUT=dest, PROGRESS=dest.with_suffix('.json'),
                                checkpoints=lambda:{},collect=lambda:[('a',report),('b',report)]), \
                 patch.object(pdf.lab,'entries',return_value={}), patch.object(pdf.lab,'build') as build:
                pdf.export()
                build.assert_not_called()
                self.assertTrue(dest.read_bytes().startswith(b'%PDF'))
                self.assertIn('2 reports',pdf.PROGRESS.read_text())
