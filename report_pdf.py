"""Create one searchable PDF of the lab's saved experiments and evaluations."""
import sys
from datetime import datetime
from pathlib import Path

import lab_reports as lab
from train import ROOT, checkpoints, publish

# Ubuntu provides python3-reportlab outside the project's PyTorch environment.
try:
    import reportlab
except ModuleNotFoundError:
    sys.path.append('/usr/lib/python3/dist-packages')
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

OUTPUT = ROOT / 'AI-Learning-Lab-reports.pdf'
PROGRESS = ROOT / '.pdf-progress.json'
W, H = A4
L, RIGHT = 34, W-34
INK, GREEN, LIGHT, MUTED = '#163c35', '#106650', '#ecf4f0', '#49685f'
for name, suffix in [('Body', ''), ('Bold', '-Bold')]:
    pdfmetrics.registerFont(TTFont(name, '/usr/share/fonts/truetype/dejavu/DejaVuSans'+suffix+'.ttf'))


def missing_runs(files, reports):
    covered = {(r['run'], row['step']) for r in reports for row in r['rows']}
    return sorted({f.parent.name for f in files.values() if (f.parent.name, int(f.stem)) not in covered})


def wrap(text, size, width, font='Body'):
    lines = []
    for line in str(text).splitlines():
        # Keep spaces in model answers and break unspaced output at a glyph.
        while pdfmetrics.stringWidth(line, font, size) > width:
            low, high = 1, len(line)
            while high-low > 1:
                mid = (low+high)//2
                if pdfmetrics.stringWidth(line[:mid], font, size) <= width:
                    low = mid
                else:
                    high = mid
            cut = line.rfind(' ', 0, low)+1 or low
            lines.append(line[:cut])
            line = line[cut:]
        lines.append(line)
    return lines or ['']


class Book:
    def __init__(self, path):
        self.c = Canvas(str(path), pagesize=A4, pageCompression=1)
        self.c.setTitle('AI Learning Lab | All reports')
        self.c.setAuthor('AI Learning Lab')
        self.date = datetime.now().astimezone().strftime('%d %b %Y  %H:%M %Z')
        self.number = 0

    def text(self, x, y, value, size=9, color=INK, font='Body'):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(x, y, str(value))

    def band(self, y, height, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(L, y-height, RIGHT-L, height, fill=1, stroke=0)

    def page(self, section, title, subtitle='', anchor=None, level=0):
        if self.number:
            self.c.showPage()
        self.number += 1
        if anchor:
            self.c.bookmarkPage(anchor)
            self.c.addOutlineEntry(title, anchor, level=level, closed=True)
        self.text(L, H-38, 'AI LEARNING LAB    /    '+section.upper(), 9, GREEN, 'Bold')
        self.text(L, 22, self.date, 8, MUTED)
        self.text(RIGHT-45, 22, f'Page {self.number}', 8, MUTED)
        self.y = H-70
        self.paragraph(title, 18, INK, 'Bold')
        if subtitle:
            self.paragraph(subtitle, 9, MUTED)
        self.y -= 7

    def paragraph(self, text, size=9, color=INK, font='Body'):
        for line in wrap(text, size, RIGHT-L, font):
            self.text(L, self.y, line, size, color, font)
            self.y -= size+4

    def table(self, headers, widths, rows, repeat, links=False, size=8):
        # Reprint the table header and context whenever a row moves to a new page.
        widths = [(RIGHT-L)*w/sum(widths) for w in widths]
        head = True
        for index, row in enumerate(rows):
            cells = [wrap(v, size, w-12) for w, v in zip(widths, row)]
            height = max(map(len, cells))*(size+3)+8
            if self.y-height-(22 if head else 0) < 42:
                self.page(*repeat)
                head = True
            if head:
                self.band(self.y, 22, INK)
                x = L
                for w, label in zip(widths, headers):
                    self.text(x+6, self.y-14, label, 8, '#ffffff', 'Bold')
                    x += w
                self.y -= 22
                head = False
            if index%2 == 0:
                self.band(self.y, height, LIGHT)
            if links:
                self.c.linkRect('', f'report{index}', (L,self.y-height,RIGHT,self.y), thickness=0)
            x = L
            for w, lines in zip(widths, cells):
                for i, line in enumerate(lines):
                    color = GREEN if line == 'Yes' else '#98451c' if line == 'No' else INK
                    self.text(x+6, self.y-size-3-i*(size+3), line, size, color)
                x += w
            self.y -= height

    def overview(self, reports, poems, count):
        self.page('Archive', 'All training reports', 'Select a report below or use the PDF bookmarks to jump to a saved step.', 'index')
        self.paragraph(f'{len(reports)} reports    /    {count} saved model steps    /    {len(poems)} poem evaluations', 12, GREEN, 'Bold')
        self.paragraph('The table shows the final step of each report. Test scores count exact answers. Poem scores measure the share of next characters predicted correctly given the original text. Compare scores only across matching test sets.')
        self.paragraph('Each report includes every saved step and its test answers. The appendices list individual poem evaluations and all recorded training losses. A dash means no measurement was recorded.')
        self.paragraph('Scoring dates appear on each report. A report created later may use a newer test set than the one available during training. Only models saved to disk can be scored retrospectively.')
        self.y -= 6
        rows = []
        for i, (_, r) in enumerate(reports, 1):
            last = r['rows'][-1]
            rows.append([i, r['name'], last['step'], f"{last['test']}/{r['testCount']}",
                         pct(last['if.txt']), pct(last['gunga_din.txt'])])
        self.table(['No.', 'Report', 'Step', 'Tests', 'If—', 'Gunga Din'], [32,246,53,53,57,75],
                   rows, ('Archive', 'Report index'), links=True)

    def report(self, index, key, r, settings):
        section = f'Report {index+1:02}   /   {r["run"]}'
        stamp = datetime.fromisoformat(r['date']).strftime('%d %b %Y, %H:%M %z')
        self.page(section, r['name'], 'Scored '+stamp+'   ·   '+key, f'report{index}')
        self.paragraph('Version   '+settings.get('version','0.1' if settings else '—')+
                       '      Saved steps   '+str(len(r['rows']))+'      Questions per step   '+str(r['testCount']))
        self.paragraph('Starting model   '+(r['parent'] or 'New model'))
        self.paragraph(f"Learning rate   {r['rate'] or '—'}      Batch size   {settings.get('batch','—')}      Test questions also in training   {r['overlap']}")
        self.paragraph('Test set ID   '+r['testVersion'], 8, MUTED)
        self.paragraph('Poems   '+r['poemVersion'], 8, MUTED)
        self.paragraph('Training material   '+(r.get('trainVersion') or 'Unavailable'), 8, MUTED)
        self.y -= 6
        loss = dict(r['history'])
        scores = []
        for row in r['rows']:
            step = row['step']
            train = '—' if row['train'] is None else f"{row['train']}/{r['trainCount']}"
            scores.append([step, train, f"{row['test']}/{r['testCount']}", pct(row['if.txt']),
                           pct(row['gunga_din.txt']), f'{loss[step]:.6f}' if step in loss else '—'])
        self.table(['Step','Training','Tests','If—','Gunga Din','Batch loss'], [65,100,80,75,89,90],
                   scores, (section,'Saved steps'))
        if self.y > 270 and len(scores)>1 and r['rows'][-1]['step'] > r['rows'][0]['step']:
            self.chart(r)
        for row in r['rows']:
            step = row['step']
            title = f"Step {step:,}   /   Test answers"
            subtitle = f"{row['test']} of {r['testCount']} exact matches    ·    {r['name']}"
            self.page(section, title, subtitle, f'run{index}step{step}', 1)
            answers = [[j,a['question'],a['expected'],a['answer'] or '(empty)','Yes' if a['correct'] else 'No']
                       for j,a in enumerate(row['answers'],1)]
            self.table(['No.','Question','Expected','Model answer','Match'],[30,165,99,184,46],
                       answers,(section,title+' (continued)',subtitle))

    def chart(self, r):
        import itertools
        self.y -= 36
        self.paragraph('Accuracy by saved step', 12, INK, 'Bold')
        rows = r['rows']
        series = [('Tests','test',r['testCount'],GREEN), ('If—','if.txt',100,'#336bb0'),
                  ('Gunga Din','gunga_din.txt',100,'#c55b24'),('Training','train',r['trainCount'],'#864989')]
        x0, x1, y = L+38, RIGHT-15, self.y-150
        for n in (0,25,50,75,100):
            self.text(L,y+n*1.2-3,str(n)+'%',8,MUTED)
            self.c.setStrokeColor(HexColor('#d4e2db'))
            self.c.line(x0,y+n*1.2,x1,y+n*1.2)
        first, last = rows[0]['step'], rows[-1]['step']
        self.text(x0,y-16,first,8,MUTED)
        self.text(x1-18,y-16,last,8,MUTED)
        for i,(label,key,total,color) in enumerate(series):
            if not total:
                continue
            self.text(x0+105*i,self.y-6,label,9,color,'Bold')
            points = [(x0+(x1-x0)*(row['step']-first)/(last-first), y+120*row[key]/total)
                      for row in rows if row[key] is not None]
            self.c.setStrokeColor(HexColor(color))
            for a,b in itertools.pairwise(points):
                self.c.line(*a,*b)
            for a,b in points:
                self.c.circle(a,b,2,fill=1,stroke=0)

    def poems(self, poems):
        title = 'Saved poem evaluations'
        note = 'Streaks count correct characters. Opening starts after the prompt. The final column shows the first expected and predicted characters using quoted text.'
        self.page('Appendix A',title,note,'poems')
        rows=[]
        versions={}
        for key, report in poems:
            for entry in report['results']:
                if 'error' in entry:
                    rows.append([report['checkpoint'],entry['text'],entry['error']])
                    continue
                version=(entry['text'],entry.get('sha256','Unavailable'))
                versions.setdefault(version,len(versions)+1)
                rows.append([report['checkpoint'], f"{entry['text']} [{versions[version]}]", f"{entry['correct']}/{entry['total']}",
                             f"{entry['exact']}/{entry['lines']}",entry['longest'],entry['continuation'],
                             f"{entry['loss']:.6f}",f"{entry['prompt']!r}  {entry['expected']!r} → {entry['predicted']!r}"])
        self.table(['Model / step','Text','Correct','Lines','Longest','Opening','Loss','Prompt & miss'],
                   [114,68,53,39,49,49,54,100],rows,('Appendix A',title,note),size=7.5)

        self.y -= 16
        for (name,digest),number in versions.items():
            if self.y<70:
                self.page('Appendix A','Poem text versions')
            self.paragraph(f'[{number}] {name}   {digest}',8,MUTED)

    def histories(self, reports):
        self.page('Appendix B','Recorded training losses','Each pair is a step and its batch loss, rounded to six decimals. Read across each row. Only logged steps are available.','loss')
        for index,(_,report) in enumerate(reports,1):
            title=f"Report {index:02}   /   {report['run']}"
            if self.y<125:
                self.page('Appendix B','Recorded training losses')
            self.y -= 12
            self.paragraph(title,10,GREEN,'Bold')
            history=report['history']
            if not history:
                self.paragraph('No recorded loss history.')
                continue
            pairs=[[step,f'{loss:.6f}'] for step,loss in history]
            rows=[sum(pairs[i:i+5],[]) for i in range(0,len(pairs),5)]
            self.table(['Step','Loss']*5,[40,64]*5,rows,('Appendix B',title+'   /   Training loss'),size=7.5)
            self.y-=10


def pct(n):
    return '—' if n is None else f'{n:.2f}%'


def collect():
    return sorted(((p.name,lab.read(p)) for p in lab.entries('report').values()),
                  key=lambda item:(item[1]['run'],item[1]['date']))


def export():
    files=checkpoints()
    missing=missing_runs(files,[r for _,r in collect()])
    for i,key in enumerate(missing,1):
        publish(PROGRESS,dict(message=f'Scoring run {i} of {len(missing)} · {key}'))
        lab.build(key)
    reports=collect()
    if missing_runs(files,[r for _,r in reports]):
        raise ValueError('Some saved steps could not be evaluated.')
    poems=[(name,lab.read(p)) for name,p in sorted(lab.entries('poem').items())]
    tmp=OUTPUT.with_suffix('.pdf.tmp')
    book=Book(tmp)
    book.overview(reports,poems,len(files))
    for i,(name,r) in enumerate(reports):
        publish(PROGRESS, dict(message=f'Writing report {i+1} of {len(reports)}'))
        settings=lab.read(ROOT/'checkpoints'/r['run']/'settings.json')
        book.report(i,name,r,settings)
    book.poems(poems)
    book.histories(reports)
    book.c.save()
    tmp.replace(OUTPUT)
    publish(PROGRESS,dict(message=f'{len(reports)} reports · {len(files)} saved steps · {len(poems)} poem evaluations · {book.number} pages'))


if __name__=='__main__':
    export()
