"""Versioned Q&A practice sets and repeatable checkpoint comparisons."""
import json
import re
from datetime import datetime

import knowledge
import train


def store():
    return knowledge.ROOT / 'suites'


def stamp():
    return datetime.now().strftime('%Y%m%d-%H%M%S-%f')


def load(key, reports=False):
    if not isinstance(key, str) or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[0-9]{6}', key):
        raise ValueError('Select a saved version.')
    folder = store() / 'reports' if reports else store()
    return json.loads((folder / (key + '.json')).read_text())


def question_key(question):
    return ' '.join(question.casefold().rstrip(' .?!').split())


def save(body):
    name = body['name'].strip()
    if not name or not name.isprintable() or len(name) > 60:
        raise ValueError('Give the set a name of 1 to 60 characters.')
    kind = body.get('kind', 'combined')
    if kind not in ('training', 'testing', 'combined'):
        raise ValueError('Unknown set type.')
    groups = {}
    practice = {}
    for field in ('training', 'testing'):
        if kind not in (field, 'combined'):
            groups[field] = ''
            continue
        text = body.get(field, '')
        try:
            pairs = knowledge.pairs(text) if text.strip() or field == 'testing' or kind == 'training' else []
        except ValueError as exc:
            raise ValueError(f'{field.title()} · {exc}') from exc
        seen = set()
        for prompt, answer in pairs:
            key = question_key(prompt[3:-4])
            if not key or key in seen:
                raise ValueError(f'{field.title()} · use each question once. Check ' + prompt.splitlines()[0])
            if field == 'training':
                practice[key] = answer
            elif key in practice and practice[key] != answer:
                raise ValueError('Use the same answer in both lists for ' + prompt.splitlines()[0])
            seen.add(key)
        groups[field] = ''.join(p+a+'\n\n' for p, a in pairs)
    version = stamp()
    record = dict(name=name, version=version, **groups)
    store().mkdir(parents=True, exist_ok=True)
    train.publish(store() / (version + '.json'), record)
    return record


def prepare(body):
    suite = load(body['version'])
    if not suite['training']:
        raise ValueError('Choose a saved training set.')
    checkpoint = body['checkpoint']
    path = train.checkpoints().get(checkpoint)
    if not path or int(path.stem) == 0:
        raise ValueError('Train on text first or choose a trained checkpoint.')
    options = dict(train.BASE, parent=checkpoint)
    for field in ('steps', 'interval', 'batch', 'rate'):
        options[field] = body['options'][field]
    run = train.prepare(options, qa=(suite['training'], 'suite'))
    settings = json.loads((run/'settings.json').read_text())
    settings.update(name='Q&A · '+suite['name'], suite=suite['version'])
    train.publish(run/'settings.json', settings)
    return run


def compare(version, checkpoint, baseline='', tests=None):
    suite = load(version)
    pairs = knowledge.pairs(suite['testing'] if tests is None else tests)
    files = train.checkpoints()
    runs = train.run_catalog(files)

    def description(key):
        path = files[key]
        return runs[path.parent.name]['name'] + ' · step ' + str(int(path.stem))

    if baseline == checkpoint:
        raise ValueError('Choose two different checkpoints or clear the baseline.')
    previous = knowledge.answers(files[baseline], pairs) if baseline else []
    rows = knowledge.answers(files[checkpoint], pairs)
    for i, row in enumerate(rows):
        if baseline:
            old = previous[i]
            row['before'] = old['answer']
            row['outcome'] = ('Retained' if row['correct'] else 'Regressed') if old['correct'] else (
                'Improved' if row['correct'] else 'Still incorrect')
        else:
            row['outcome'] = 'Passed' if row['correct'] else 'Failed'
    result = dict(id=stamp(), version=version, name=suite['name'], checkpoint=checkpoint,
                  model=description(checkpoint), baseline=baseline,
                  original=description(baseline) if baseline else '',
                  correct=sum(r['correct'] for r in rows), total=len(rows),
                  prior=sum(r['correct'] for r in previous), rows=rows)
    folder = store()/'reports'
    folder.mkdir(parents=True, exist_ok=True)
    train.publish(folder/(result['id']+'.json'), result)
    return result


def command(body):
    action = body['action']
    if action == 'list':
        versions = []
        for path in sorted(store().glob('*.json'), reverse=True):
            item = load(path.stem)
            if body.get('kind') in ('training', 'testing') and not item[body['kind']]:
                continue
            versions.append(dict(version=item['version'], name=item['name']))
        return versions
    if action == 'save':
        return save(body)
    if action == 'open':
        suite = load(body['version'])
        if body.get('kind') == 'training':
            return {k: suite[k] for k in ('version', 'name', 'training')}
        reports = []
        for path in sorted((store()/'reports').glob('*.json'), reverse=True):
            report = load(path.stem, True)
            if report['version'] == suite['version']:
                reports.append({k:v for k,v in report.items() if k != 'rows'})
        return dict(suite, reports=reports)
    if action == 'run':
        return compare(body['version'], body['checkpoint'], body.get('baseline', ''))
    if action == 'report':
        return load(body['id'], True)
    raise ValueError('Unknown Q&A action.')
