"""Evidence and short answer-only experiments for the portal Test page."""
import json
import re

import lab_reports
import knowledge
import train


def identity(text):
    return ' '.join(re.findall(r'[a-z0-9]+', text.casefold()))


def words(text):
    return {w for w in identity(text).split() if len(w) > 2 and w not in
            'what where when who how the did does was were are has have why which for from'.split()}


def history(checkpoint, files):
    seen = set()
    while checkpoint and checkpoint in files:
        folder = files[checkpoint].parent
        if folder in seen:
            break
        seen.add(folder)
        path = folder / 'settings.json'
        settings = json.loads(path.read_text()) if path.exists() else {}
        yield folder, settings
        checkpoint = settings.get('parent')


def diagnose(checkpoint, question):
    files = train.checkpoints()
    folder = files[checkpoint].parent
    target = identity(question)
    if not target:
        raise ValueError('Enter a question with words.')
    test = knowledge.test_set(folder)
    expected = next((a for p, a in knowledge.pairs(test['text'])
                     if identity(p[3:-4]) == target), '')
    source = 'Saved test set' if (folder/'tests.txt').exists() else 'Current test library'
    query = words(question)
    evidence = {}
    practiced = []
    gaps = False
    sources = []
    for directory, settings in history(checkpoint, files):
        name = settings.get('name') or directory.name
        if settings.get('answer_only') and (directory/'corpus.txt').exists():
            sources.append(dict(key=directory.name, name=name))
        for filename in ('corpus.txt', 'review.txt'):
            path = directory / filename
            if not path.exists():
                gaps |= filename == 'corpus.txt' or settings.get('lesson') == 'answers'
                continue
            lines = path.read_text('ascii').splitlines()
            for i, line in enumerate(lines):
                if line.startswith('A:'):
                    continue
                if line.startswith('Q:') and i+1 < len(lines) and lines[i+1].startswith('A:'):
                    answer = lines[i+1][2:].strip()
                    if identity(line[2:]) == target:
                        practiced.append(dict(name=name, answer=answer))
                        if not expected:
                            expected, source = answer, 'Saved practice answer'
                    line += ' ' + lines[i+1]
                overlap = query & words(line)
                if not overlap:
                    continue
                score = len(overlap) + (1 if expected and identity(expected) in identity(line) else 0)
                evidence.setdefault(line, (score, name, filename))
        if settings.get('parent') and settings['parent'] not in files:
            gaps = True
    ranked = sorted(evidence, key=lambda line: (-evidence[line][0], len(line)))
    return dict(expected=expected, source=source, sources=sources, practiced=practiced, incomplete=gaps,
                evidence=[dict(text=line[:350], lesson=evidence[line][1], file=evidence[line][2])
                          for line in ranked[:5]])


def prepare_branch(body, root=None):
    checkpoint = body['checkpoint']
    folder = train.checkpoints()[checkpoint].parent
    question, answer = body['question'].strip(), body['expected'].strip()
    target = identity(question)
    if not target or not answer or any(not x.isprintable() for x in (question, answer)):
        raise ValueError('Enter a single-line question and expected answer.')
    original = f'Q: {question}\nA: {answer}\n\n'
    knowledge.pairs(original)
    tests = knowledge.test_set(folder)['text']
    protected = {identity(p[3:-4]): a for p, a in knowledge.pairs(tests)}
    if target in protected and protected[target] != answer:
        raise ValueError('Expected answer differs from the test set. Review the saved answer.')
    if target not in protected:
        tests = tests.rstrip() + '\n\n' + original
    protected[target] = answer
    variants = [line.strip() for line in body['variants'].splitlines() if line.strip()]
    if not 1 <= len(variants) <= 12:
        raise ValueError('Enter 1 to 12 alternative questions, one per line.')
    for variant in variants:
        key = identity(variant)
        if not key or key in protected:
            raise ValueError('Use distinct wording. Original, duplicate and test questions are excluded.')
        protected[key] = answer
    text = ''.join(f'Q: {q}\nA: {answer}\n\n' for q in variants)
    knowledge.pairs(text)
    # Mix in other answers to discourage learning a single constant response.
    config = body.get('config', {})
    limit = config.get('review', 24)
    if type(limit) is not int or not 0 <= limit <= 512:
        raise ValueError('Review count must be between 0 and 512.')
    sources = config.get('sources')
    if sources is not None and (not isinstance(sources, list) or (limit and not sources)):
        raise ValueError('Select a review source or set review count to zero.')
    review = []
    for directory, meta in history(checkpoint, train.checkpoints()):
        if not limit:
            break
        if sources is not None and directory.name not in sources:
            continue
        if meta.get('answer_only') and (directory/'corpus.txt').exists():
            candidates = knowledge.pairs((directory/'corpus.txt').read_text('ascii'))
            candidates.sort(key=lambda pair: -len(words(question) & words(pair[0])))
            for p, a in candidates:
                key = identity(p[3:-4])
                if key not in protected and identity(a) != identity(answer):
                    review.append((p,a))
                    protected[key] = a
                if len(review) == limit:
                    break
        if len(review) == limit:
            break
    text += ''.join(p+a+'\n\n' for p,a in review)
    options = dict(train.BASE, parent=checkpoint, rate=.0001, steps=30, interval=10, batch=8)
    for field in ('steps', 'interval', 'rate', 'batch'):
        if field in config:
            options[field] = config[field]
    poems = config.get('poems', [])
    if not isinstance(poems, list) or any(p not in ('if.txt', 'gunga_din.txt') for p in poems):
        raise ValueError('Unknown poem selection.')
    if poems and (type(options['steps']) is not int or options['steps'] < 5):
        raise ValueError('Poem review needs at least 5 updates.')
    reading = '\n'.join((train.ROOT/'data'/p).read_text('ascii') for p in poems)
    run = train.prepare(options, qa=(text, 'correction'), **({'root': root} if root else {}))
    (run/'tests.txt').write_text(tests, encoding='ascii')
    settings = json.loads((run/'settings.json').read_text())
    if reading:
        (run/'review.txt').write_text(reading, encoding='ascii')
    settings.update(name=f'Correction · {question}'[:64], correction=dict(question=question, expected=answer, variants=len(variants),
                    review=len(review), requested=limit, poems=poems, sources=sources))
    train.publish(run/'settings.json', settings)
    return run


def compare(checkpoint):
    files = train.checkpoints()
    folder = files[checkpoint].parent
    settings = json.loads((folder/'settings.json').read_text())
    target = settings['correction']
    prompt = 'Q: ' + target['question'] + '\nA: '
    checks = [(prompt, target['expected'])] + knowledge.pairs((folder/'corpus.txt').read_text('ascii'))
    n = target['variants']
    checks = checks[:1+n+3]
    rows = []
    for key, path in files.items():
        if path.parent != folder:
            continue
        results = knowledge.answers(path, checks)
        rows.append(dict(id=key, step=int(path.stem), answer=results[0]['answer'],
                         correct=results[0]['correct'],
                         practiced=sum(r['correct'] for r in results[1:n+1]),
                         review=sum(r['correct'] for r in results[n+1:])))
    summary = None
    for path in sorted(lab_reports.entries('report').values(), reverse=True):
        report = lab_reports.read(path)
        if report['run'] == folder.name and [r['step'] for r in report['rows']] == [r['step'] for r in rows]:
            summary = before_after(report, target['question'])
            break
    return dict(**target, rows=rows, controls=len(checks)-1-n, parent=settings['parent'],
                summary=summary, reviewCount=len(knowledge.pairs((folder/'corpus.txt').read_text('ascii')))-n,
                options={k:settings[k] for k in ('steps','rate','batch','interval')})


def before_after(report, question):
    """Compare identical questions from one frozen report against its starting weights."""
    rows = report['rows']
    if not rows or rows[0]['step'] != int(report['parent'].split('/')[-1].split('.')[0]):
        return {'unavailable': 'The starting checkpoint is missing. No baseline comparison is possible.'}
    baseline = rows[0]['answers']
    summaries = []
    for row in rows:
        groups = {name: [] for name in ('learned', 'retained', 'forgotten', 'missed')}
        corrected = False
        for old, new in zip(baseline, row['answers'], strict=True):
            if (old['question'], old['expected']) != (new['question'], new['expected']):
                raise ValueError('Cannot compare different test questions.')
            if identity(new['question']) == identity(question):
                corrected = new['correct']
            group = ('retained' if new['correct'] else 'forgotten') if old['correct'] else (
                'learned' if new['correct'] else 'missed')
            groups[group].append(dict(question=new['question'], expected=new['expected'],
                                      before=old['answer'], after=new['answer']))
        accuracy = 100 * row['test'] / len(baseline)
        poems = [row['if.txt'], row['gunga_din.txt']]
        summaries.append(dict(step=row['step'], groups=groups, correct=row['test'], accuracy=accuracy,
                              poems=poems, corrected=corrected, score=accuracy/2+sum(poems)/4))
    eligible = [s for s in summaries if s['corrected']]
    best = max(eligible, key=lambda s: (s['score'], -s['step'])) if eligible else None
    return dict(total=len(baseline), rows=summaries, best=best['step'] if best else None)
