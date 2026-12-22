"""Model map, reusable reading library and previewed disk operations."""
import hashlib
import secrets
from contextlib import ExitStack
import fcntl
from uuid import uuid4

import lessons
import lab_reports as reports
import train

DOCUMENTS = train.ROOT / 'knowledge' / 'documents'
pending = {}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def documents():
    items = {}
    for path in DOCUMENTS.glob('*.json'):
        if path.is_symlink() or len(path.stem) != 32 or not path.stem.isalnum():
            continue
        items[path.stem] = reports.read(path)
    return items


def save_document(body):
    key = body['id']
    if key:
        if documents()[key]['version'] != body['version']:
            raise ValueError('Document changed elsewhere. Copy your edits before refreshing.')
    else:
        key = uuid4().hex
    title, group = (body[k].strip() for k in ('title', 'group'))
    if any(not s or len(s) > 80 or not s.isprintable() for s in (title, group)):
        raise ValueError('Enter a title and collection of up to 80 printable characters.')
    text = body['text'].replace('\r\n', '\n').replace('\r', '\n').expandtabs(4)
    if not text.strip() or not text.isascii() or not text.replace('\n','').isprintable():
        raise ValueError('Use plain ASCII text with straight quotes and no control characters.')
    DOCUMENTS.mkdir(parents=True, exist_ok=True)
    train.publish(DOCUMENTS / (key+'.json'), dict(title=title, group=group, text=text, version=uuid4().hex))
    return dict(id=key)


def materials():
    items = documents()
    for key, title, text in [
        ('english', 'English', lessons.english()),
        ('facts', 'Facts', lessons.fact_library()['text']),
        ('stories', 'Four short stories', lessons.STORIES),
        *[(name, train.text_title(name), (train.ROOT/'data'/name).read_text())
          for name in ('if.txt', 'gunga_din.txt')]
    ]:
        items[key] = dict(title=title, group='Lab', text=text, version=digest(text))
    return items


def snapshot(selection):
    items = materials()
    if not isinstance(selection, dict) or not selection:
        raise ValueError('Select at least one text.')
    chosen = [items[key] for key in selection]
    if any(items[key]['version'] != version for key, version in selection.items()):
        raise ValueError('Material changed. Reload and review your selection.')
    return chosen


def catalog():
    files = train.checkpoints()
    runs = train.run_catalog(files)
    for key, run in runs.items():
        folder = train.ROOT/'checkpoints'/key
        meta = reports.read(folder/'station.json')
        settings = reports.read(folder/'settings.json')
        run.update(notes=meta.get('notes',''), archived=meta.get('archived',False),
                   steps=[], size=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
                   suite=settings.get('suite'), correction=settings.get('correction'),
                   sources=settings.get('sources', []))
    scores = {}
    for path in sorted(reports.entries('report').values()):
        report = reports.read(path)
        for row in report['rows']:
            scores[report['run'], row['step']] = dict(
                train=row['train'], training=report['trainCount'], test=row['test'],
                testing=report['testCount'], version=report['testVersion'], overlap=report['overlap'],
                poems={k: row[k] for k in ('if.txt','gunga_din.txt')})
    for key, path in files.items():
        run = path.parent.name
        step = int(path.stem)
        score = scores.get((run, step), {})
        if not score:
            result = reports.read(reports.storage('poem')/f'{run}-{path.stem}.json')
            score['poems'] = {r['text']: 100*r['correct']/r['total']
                              for r in result.get('results',[]) if r.get('total')}
        runs[run]['steps'].append(dict(id=key, step=step, **score))
    return runs


def descendants(key, runs):
    branch = {key}
    while True:
        children = {k for k,r in runs.items() if r['parent'].split('/')[0] in branch}
        if children <= branch:
            return branch
        branch.update(children)


def plan(key, mode):
    files = train.checkpoints()
    runs = train.run_catalog(files)
    if key not in runs or mode not in ('branch','model','trim','trim_branch'):
        raise ValueError('Choose a saved station and deletion type.')
    keys = descendants(key, runs) if mode in ('branch', 'trim_branch') else {key}
    folders = reports.entries('run')
    paths = []
    removed = set()
    trimming = mode in ('trim', 'trim_branch')
    trimmed = []
    if trimming:
        steps = {k: [] for k in sorted(keys)}
        for step, path in files.items():
            if path.parent.name in keys and path.parent == folders[path.parent.name]:
                steps[path.parent.name].append(step)
        used = {r['parent'] for r in runs.values()}
        used.update(reports.read(p/'settings.json').get('parent') for p in reports.entries('run', True).values())
        # train.checkpoints orders each run by numeric step.
        for k, saved in steps.items():
            unused = [s for s in saved[:-1] if s not in used]
            if unused:
                removed.update(unused)
                trimmed.append(dict(name=runs[k]['name'], steps=[int(files[s].stem) for s in unused]))
        if not removed:
            raise ValueError('No unused intermediate steps to remove.')
        paths.extend(files[s] for s in sorted(removed))
    else:
        for k in sorted(keys):
            folder = folders[k]
            if folder.parent.is_symlink():
                raise ValueError('Unexpected storage link.')
            for p in sorted(folder.iterdir()):
                if p.name not in ('settings.json','station.json','corpus.txt','review.txt','tests.txt',
                                  'worker.log','status.json','pause','stop') and p not in files.values():
                    raise ValueError('Unexpected files in this run. Inspect it before deleting.')
                paths.append(p)
        removed = {s for s,p in files.items() if p.parent.name in keys}
    count = 0
    for kind in ('poem', 'report'):
        for p in sorted(reports.entries(kind).values()):
            item = reports.read(p)
            if (kind == 'poem' and item.get('checkpoint') in removed or
                    kind == 'report' and not trimming and item.get('run') in keys):
                paths.append(p)
                count += 1
    if any(p.is_symlink() or p.parent.is_symlink() or not p.is_file() for p in paths):
        raise ValueError('Unexpected storage entry.')
    signature = [(str(p), p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    summary = dict(names=[runs[k]['name'] for k in sorted(keys)], steps=len(removed),
                   reports=count, size=sum(s[2] for s in signature),
                   detached=[r['name'] for k,r in runs.items() if k not in keys and r['parent'] in removed])
    if trimming:
        summary['trimmed'] = trimmed
    return summary, signature, paths, ([] if trimming else [folders[k] for k in sorted(keys, reverse=True)])


def manage(body):
    action = body['action']
    if action == 'save':
        return save_document(body)
    key = body['key']
    if action == 'edit':
        folder = reports.entries('run')[key]
        name, notes = body['name'].strip(), body['notes'].strip()
        if not name or not name.isprintable() or len(name)>160 or len(notes)>4000:
            raise ValueError('Use a short station name and notes up to 4000 characters.')
        train.publish(folder/'station.json', dict(name=name, notes=notes, archived=body['archived'] is True))
        return {}
    if action not in ('preview', 'delete'):
        raise ValueError('Unknown operation.')
    with ExitStack() as stack:
        for folder in reports.entries('run').values():
            settings = folder / 'settings.json'
            if settings.is_file():
                handle = stack.enter_context(settings.open())
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError('Wait for the active training worker to finish.')
        return removal(body, key, action)


def removal(body, key, action):
    mode = body['mode']
    summary, signature, paths, folders = plan(key, mode)
    ticket = (key, mode, summary, signature)
    if action == 'preview':
        if len(pending) >= 32:
            pending.pop(next(iter(pending)))
        token = secrets.token_urlsafe()
        pending[token] = ticket
        return dict(summary, token=token)
    if pending.pop(body['token'], None) != ticket:
        raise ValueError('Selection changed. Review a new preview.')
    # Remove reports and checkpoints before their run metadata.
    for path in sorted(paths, key=lambda p: p.parent in folders and p.suffix != '.pt'):
        path.unlink()
    for folder in folders:
        folder.rmdir()
    return {}
