"""Single CPU training worker for the terminal and Training Lab."""
import fcntl
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import lessons
import torch
from torch.nn.functional import cross_entropy
from evaluate import evaluate
from model.config import ModelConfig
from model.tokenizer import CharacterTokenizer
from model.transformer import LanguageModel

ROOT = Path(__file__).resolve().parent
BASE = dict(name='', parent='', texts=['if.txt'], steps=2000, rate=.003, batch=8, interval=500)


def text_title(filename):
    return {'if.txt': 'If—', 'gunga_din.txt': 'Gunga Din'}.get(filename, Path(filename).stem)


def run_catalog(files):
    """Display labels are independent of permanent checkpoint paths."""
    titles = {'20261217-133441': 'If— · Original',
              '20261217-153433-419715': 'If— · Extended',
              '20261217-162728-846211': 'Gunga Din · From scratch'}
    runs = {}
    for file in files.values():
        key = file.parent.name
        if key in runs:
            continue
        path = file.parent / 'settings.json'
        meta = json.loads(path.read_text()) if path.exists() else {}
        texts = meta.get('texts', ['if.txt'] if key == '20261217-133441' else [])
        title = meta.get('name') or titles.get(key) or ' + '.join(map(text_title, texts)) or key
        base = title
        if meta.get('answer_only'):
            # Older branches embedded every ancestor's step and version in the name.
            match = re.search(r'(?: · step [0-9]+ · KL[0-9]{8}-[0-9]{6}(?: [(][0-9]+[)])?)+$', title)
            if match:
                base = title[:match.start()]
                stamp = title.rsplit(' · KL', 1)[1].split()[0]
                title = f"{base} · step {int(Path(meta['parent']).stem)} · KL{stamp}"
            title += f" · LR {meta['rate']}"
        station = file.parent / 'station.json'
        if station.exists():
            title = json.loads(station.read_text())['name']
        version = meta.get('version', '0.1')
        runs[key] = dict(version=version, lesson=meta.get('lesson', ''), name=title, base=base, texts=texts, parent=meta.get('parent', ''))
    # Disambiguate repeated names while keeping timestamps out of ordinary menus.
    seen = {}
    for run in runs.values():
        title = run['name']
        seen[title] = seen.get(title, 0) + 1
        if seen[title] > 1:
            run['name'] += f" ({seen[title]})"
    return runs


def checkpoints():
    files = (ROOT / 'checkpoints').glob('*/*.pt')
    return {f'{p.parent.name}/{p.name}': p for p in sorted(
        (p for p in files if p.stem.isdigit()), key=lambda p: (p.parent.name, int(p.stem)))}


def publish(path, data):
    # Readers only see complete files, including during a checkpoint save.
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def prepare(options, root=ROOT / 'checkpoints', *, qa=None, materials=None):
    options = dict(options)
    version = options.pop('version', None)
    lesson = options.pop('lesson', '')
    if lesson and (lesson not in lessons.TITLES or qa is not None):
        raise ValueError('Choose one lesson')
    tests = None
    name = options.setdefault('name', '')
    if not isinstance(name, str) or len(name) > 64 or not name.isprintable():
        raise ValueError('Use a run name of at most 64 printable characters')
    options['name'] = name.strip()
    if qa is not None:
        options['texts'] = ['Knowledge Lab']
    if set(options) != set(BASE):
        raise ValueError('Missing or unexpected settings')
    for key, maximum in [('steps', 20000), ('interval', 20000), ('batch', 32)]:
        if type(options[key]) is not int or not 1 <= options[key] <= maximum:
            raise ValueError(f'Invalid {key}')
    if options['steps'] // options['interval'] > 100:
        raise ValueError('Increase the save interval to keep at most 100 periodic saves.')
    if type(options['rate']) not in (int, float) or not 0.000001 <= options['rate'] <= .1:
        raise ValueError('Invalid learning rate')
    files = checkpoints()
    if (qa is not None or options['parent']) and options['parent'] not in files:
        raise ValueError('Select an existing checkpoint')
    parent = options['parent']
    if parent:
        inherited = run_catalog(files)[files[parent].parent.name]['version']
        if version and version != inherited:
            raise ValueError('Continue with the saved version or start a new model')
        version = inherited
    elif version is None:
        version = '0.1'
    if version not in ('0.1', '0.2'):
        raise ValueError('Unknown model version')
    options.update(version=version, lesson=lesson)
    sources = {p.name: p for p in (ROOT / 'data').glob('*.txt')}
    names = options['texts']
    if materials:
        if lesson or qa is not None:
            raise ValueError('Choose a lesson or library materials.')
        options['texts'] = names = [m['title'] for m in materials]
        options['sources'] = [dict(title=m['title'], group=m['group'], version=m['version'],
                                   length=len(m['text'])) for m in materials]
        corpus = '\n'.join(m['text'] for m in materials)
    elif lesson:
        options['name'] = options['name'] or f'Version {version} · {lessons.TITLES[lesson]}'
        options['texts'] = [lessons.TITLES[lesson]]
        if lesson == 'answers':
            corpus, tests = lessons.questions()
            options['texts'] = ['Knowledge Lab']
        else:
            corpus = lessons.reading(lesson)
    elif qa is not None:
        corpus, stamp = qa
        parent = files[options['parent']]
        title = run_catalog(files)[parent.parent.name]['base']
        options['name'] = f'{title} · step {int(parent.stem)} · KL{stamp}'
    elif not isinstance(names, list) or not names or any(n not in sources for n in names):
        raise ValueError('Choose training material')
    if not options['name']:
        options['name'] = ' + '.join(text_title(n) for n in names)[:64]
    if not lesson and qa is None and not materials:
        corpus = '\n'.join(sources[n].read_text(encoding='ascii') for n in names)
    if qa is None and len(corpus) <= ModelConfig().context_length:
        raise ValueError('Training text must exceed 128 ASCII characters')
    run = root / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    run.mkdir(parents=True)
    (run / 'corpus.txt').write_bytes(corpus.encode('ascii'))
    if tests is not None:
        (run / 'tests.txt').write_text(tests, encoding='ascii')
        (run / 'review.txt').write_text(lessons.reading('reading'), encoding='ascii')
    publish(run / 'settings.json', dict(options, answer_only=qa is not None or tests is not None, sha256=hashlib.sha256(corpus.encode()).hexdigest(),
                                        torch=str(torch.__version__), python=sys.version))
    return run


def train(run):
    torch.set_num_threads(1)
    settings = json.loads((run / 'settings.json').read_text())
    raw = (run / 'corpus.txt').read_bytes()
    if hashlib.sha256(raw).hexdigest() != settings['sha256']:
        raise ValueError('Training snapshot changed')
    parent = settings['parent']
    state = torch.load(checkpoints()[parent], map_location='cpu', weights_only=True) if parent else None
    config = ModelConfig(**state['config']) if state else ModelConfig()
    if not state and settings.get('version') == '0.2':
        config = ModelConfig(version='0.2', embedding_dim=128, num_heads=4, num_layers=4)
    torch.manual_seed(config.random_seed)
    model = LanguageModel(config)
    ids = torch.tensor(CharacterTokenizer(config).encode(raw.decode('ascii')))
    answer_only = settings.get('answer_only', False)
    if answer_only:
        from knowledge import pairs
        examples = pairs(raw.decode('ascii'))
        width = max(len(p + a) for p, a in examples)
        inputs = torch.zeros((len(examples), width), dtype=torch.long)
        targets = torch.full_like(inputs, -100)  # Cross entropy ignores prompts and padding.
        for row, (prompt, answer) in enumerate(examples):
            sequence = torch.tensor(list((prompt + answer + '\n').encode('ascii')))
            inputs[row, :len(sequence)-1] = sequence[:-1]
            targets[row, len(prompt)-1:len(sequence)-1] = sequence[len(prompt):]
    review = settings.get('lesson') == 'answers' or bool(settings.get('correction', {}).get('poems'))
    if review:
        ids = torch.tensor(list((run / 'review.txt').read_bytes()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['rate'])
    initial = 0
    mode = 'Fresh weights'
    if state:
        model.load_state_dict(state['weights'])
        initial = state['step']
        mode = 'Loaded weights · new optimizer and sampling sequence'
        if 'optimizer' in state and 'rng' in state:
            optimizer.load_state_dict(state['optimizer'])
            optimizer.param_groups[0]['lr'] = settings['rate']
            torch.set_rng_state(state['rng'])
            mode = 'Restored weights, optimizer and sampling state'

    target = initial + settings['steps']
    step = initial
    history, saved = [], []
    start = time.monotonic()
    cpu = time.process_time()
    paused = 0
    loss_value = None

    def report(status):
        elapsed = max(.000001, time.monotonic() - start - paused)
        memory = None
        try:
            lines = Path('/proc/self/smaps_rollup').read_text().splitlines()
            memory = sum(int(s.split()[1]) for s in lines
                         if s.startswith(('Private_Clean:', 'Private_Dirty:'))) / 1024
        except OSError:
            pass
        publish(run / 'status.json', dict(status=status, mode=mode, initial=initial,
                step=step, target=target, history=history, saved=saved, loss=loss_value,
                pid=os.getpid(), elapsed=elapsed, memory=memory,
                cpu=100 * (time.process_time() - cpu) / elapsed))

    def save():
        tmp = run / 'saving.tmp'
        torch.save(dict(weights=model.state_dict(), config=vars(config), step=step,
                        optimizer=optimizer.state_dict(), rng=torch.get_rng_state()), tmp)
        tmp.replace(run / f'{step:04}.pt')
        saved.append(step)

    def finish(status):
        if settings.get('suite'):
            report(status)
            return
        # Freeze training measurements before scoring the saved file.
        report('Evaluating')
        path = run / 'status.json'
        summary = json.loads(path.read_text())
        try:
            evaluate(run / f'{step:04}.pt')
        except Exception as exc:
            summary['error'] = f'Checkpoint saved. Evaluation failed: {exc}'
        summary['status'] = status
        publish(path, summary)

    save()
    report('Running')
    while step < target:
        if (run / 'pause').exists():
            since = time.monotonic()
            report('Paused')
            while (run / 'pause').exists() and not (run / 'stop').exists():
                time.sleep(.1)
            paused += time.monotonic() - since
        if (run / 'stop').exists():
            if saved[-1] != step:
                save()
            finish('Stopped')
            return

        # Revisit reading every fifth update to help retain earlier lessons.
        if answer_only and not (review and (step - initial + 1) % 5 == 0):
            rows = torch.randint(len(examples), (settings['batch'],))
            x, y = inputs[rows], targets[rows]
        else:
            length = config.context_length
            starts = torch.randint(len(ids) - length, (settings['batch'], 1))
            batch = ids[starts + torch.arange(length + 1)]
            x, y = batch[:, :-1], batch[:, 1:]
        logits = model(x)
        loss = cross_entropy(logits.transpose(1, 2), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        step += 1
        loss_value = loss.item()
        if step % 100 == 0:
            print(step, 'batch loss', round(loss_value, 4), flush=True)
        if step == target or (step - initial) % settings['interval'] == 0 or (not parent and step == 100):
            save()
        if step % 10 == 0 or step == saved[-1] or step == initial + 1:
            history.append([step, loss_value])
            if step < target:
                report('Running')
    finish('Complete')


if __name__ == '__main__':
    directory = Path(sys.argv[1]) if len(sys.argv) == 2 else prepare(BASE)
    print(directory, flush=True)
    # Keep disk cleanup out of terminal runs and workers surviving a server restart.
    with (directory/'settings.json').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        train(directory)
