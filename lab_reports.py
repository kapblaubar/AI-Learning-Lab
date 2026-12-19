"""Evaluate complete runs in a separate process. No training or model writes."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import evaluate
import knowledge
from train import ROOT, checkpoints, publish, run_catalog

STORE = ROOT / 'lab_reports'
TRASH = ROOT / '.lab-trash'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


@torch.inference_mode()
def training_hits(model, pairs):
    # Causal masking means all target characters match iff greedy decoding
    # produces the exact answer and newline. Ignore prompt and padding.
    hits = 0
    allowed = torch.tensor([10, *range(32, 127)])
    for start in range(0, len(pairs), 32):
        group = pairs[start:start+32]
        width = max(len(p+a) for p, a in group)
        x = torch.zeros((len(group), width), dtype=torch.long)
        y = torch.full_like(x, -1)
        for i, (prompt, answer) in enumerate(group):
            seq = torch.tensor(list((prompt+answer+'\n').encode('ascii')))
            x[i, :len(seq)-1] = seq[:-1]
            y[i, len(prompt)-1:len(seq)-1] = seq[len(prompt):]
        predicted = allowed[model(x)[:, :, allowed].argmax(-1)]
        hits += int(((predicted == y) | (y == -1)).all(1).sum())
    return hits


def build(key):
    torch.set_num_threads(1)
    files = checkpoints()
    run = run_catalog(files)[key]
    folder = ROOT / 'checkpoints' / key
    settings = read(folder / 'settings.json')
    status = read(folder / 'status.json')
    tests = knowledge.test_set(folder)
    questions = knowledge.pairs(tests['text'])
    pairs = []
    if settings.get('answer_only'):
        raw = (folder / 'corpus.txt').read_bytes()
        if hashlib.sha256(raw).hexdigest() != settings['sha256']:
            raise ValueError('Training snapshot changed')
        pairs = knowledge.pairs(raw.decode('ascii'))
    seen = {p.casefold() for p, _ in pairs}
    overlap = sum(p.casefold() in seen for p, _ in questions)
    poems = {name: (ROOT / 'data' / name).read_text(encoding='ascii')
             for name in ('if.txt', 'gunga_din.txt')}
    rows = []
    for path in files.values():
        if path.parent != folder:
            continue
        state = torch.load(path, map_location='cpu', weights_only=True)
        config = knowledge.ModelConfig(**state['config'])
        model = knowledge.LanguageModel(config)
        model.load_state_dict(state['weights'])
        model.eval()
        answers = knowledge.answers(path, questions)
        row = dict(step=state['step'], train=training_hits(model, pairs) if pairs else None,
                   test=sum(r['correct'] for r in answers), answers=answers)
        for name, text in poems.items():
            scores = evaluate.score(model, config.context_length, text)
            row[name] = 100 * scores['correct'] / scores['total']
        rows.append(row)
    now = datetime.now().astimezone()
    report = dict(run=key, name=run['name'], parent=run['parent'], rate=settings.get('rate'),
                  date=now.isoformat(), history=status.get('history', []), rows=rows,
                  trainCount=len(pairs), testCount=len(questions), overlap=overlap,
                  trainVersion=settings.get('sha256'), testVersion=tests['version'],
                  poemVersion=hashlib.sha256(json.dumps(poems).encode()).hexdigest())
    STORE.mkdir(exist_ok=True)
    publish(STORE / (now.strftime('%Y%m%d-%H%M%S-%f')+'.json'), report)


if __name__ == '__main__':
    for key in sys.argv[1:]:
        build(key)


def storage(kind):
    return {'run': ROOT / 'checkpoints', 'report': STORE, 'poem': ROOT / 'evaluations'}[kind]


def entries(kind, deleted=False):
    folder = TRASH / kind if deleted else storage(kind)
    if not folder.exists():
        return {}
    return {p.name: p for p in folder.iterdir() if not p.is_symlink() and
            ((kind == 'run' and p.is_dir() and any(p.glob('[0-9]*.pt'))) or
             (kind != 'run' and p.is_file() and p.suffix == '.json'))}


def move(kind, key, restore=False):
    # Resolve by direct directory membership. Never take a path from the browser.
    source = entries(kind, restore).get(key)
    if source is None:
        raise ValueError('Item unavailable. Refresh the list.')
    destination = (storage(kind) if restore else TRASH / kind) / source.name
    if destination.exists() or destination.is_symlink():
        raise ValueError('A copy already exists at the destination.')
    if kind == 'run' and not restore:
        live = entries('run')
        if len(live) <= 1:
            raise ValueError('Keep at least one run available.')
        for other, path in live.items():
            parent = read(path / 'settings.json').get('parent', '')
            if parent.startswith(key+'/'):
                raise ValueError(f'Run {other} uses this parent. Move that branch to Trash first.')
    destination.parent.mkdir(exist_ok=True, parents=True)
    source.rename(destination)


def overview():
    reports = {}
    for key, path in sorted(entries('report').items(), reverse=True):
        report = read(path)
        for row in report['rows']:
            row.pop('answers')
        reports[key] = report
    trash = []
    for kind in ('run', 'report', 'poem'):
        for key, path in entries(kind, True).items():
            title = read(path / 'settings.json').get('name') if kind == 'run' else read(path).get('name')
            trash.append(dict(kind=kind, key=key, name=title or ''))
    return dict(reports=reports, trash=trash, poems=sorted(entries('poem'), reverse=True),
                runs=run_catalog(checkpoints()))
