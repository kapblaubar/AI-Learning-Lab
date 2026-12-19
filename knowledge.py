"""Plain-text Q/A library, separate from the poetry corpus."""
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path

import torch

from model.config import ModelConfig
from model.transformer import LanguageModel

ROOT = Path(__file__).resolve().parent / 'knowledge'
FILES = ('training', 'testing')


def pairs(text):
    pending = None
    seen = set()
    result = []
    for number, line in enumerate(text.split('\n'), 1):
        line = line.strip()
        if not line:
            continue
        prefix = 'A:' if pending else 'Q:'
        if not line.isascii() or not line.isprintable():
            raise ValueError(f'Line {number} needs printable ASCII characters')
        if not line.startswith(prefix) or not line[2:].strip():
            raise ValueError(f'Line {number} needs {prefix} followed by text')
        value = line[2:].strip()
        if pending is None:
            if value.casefold() in seen:
                raise ValueError(f'Duplicate question on line {number}')
            seen.add(value.casefold())
            pending = value
        else:
            prompt = f'Q: {pending}\nA: '
            if len(prompt + value) > ModelConfig().context_length:
                raise ValueError(f'Pair ending on line {number} exceeds 128 tokens')
            result.append((prompt, value))
            pending = None
    if pending:
        raise ValueError('Missing the last answer')
    if not result:
        raise ValueError('Enter at least one Q/A pair')
    return result


def library():
    data = {}
    for key in FILES:
        path = ROOT / (key + '.txt')
        text = path.read_text()
        modified = path.stat().st_mtime
        data[key] = dict(text=text, stamp=datetime.fromtimestamp(modified).strftime('%Y%m%d-%H%M%S'), version=hashlib.sha256(text.encode()).hexdigest(),
                         saved=datetime.fromtimestamp(modified, timezone.utc).isoformat())
    return data


def validate(data):
    groups = {}
    for key in FILES:
        try:
            groups[key] = pairs(data[key]['text'])
        except ValueError as error:
            raise ValueError(f'{key.title()} · {error}') from error
    questions = {p.casefold() for p, _ in groups['training']}
    for prompt, _ in groups['testing']:
        if prompt.casefold() in questions:
            raise ValueError('Both editors contain ' + prompt.splitlines()[0])
    return groups


def test_set(folder):
    """Use the lesson's frozen test list for both reports and quick tests."""
    path = folder / 'tests.txt'
    if not path.exists():
        return library()['testing']
    raw = path.read_bytes()
    return dict(text=raw.decode('ascii'), version=hashlib.sha256(raw).hexdigest())


def command(body, files):
    data = library()
    key = body['key']
    if key not in FILES or body['version'] != data[key]['version']:
        raise ValueError('File changed on disk. Copy your edits and reload.')
    if body['action'] in ('validate', 'save'):
        changed = data[key]['text'] != body['text']
        data[key]['text'] = body['text']
        groups = validate(data)
        if body['action'] == 'save' and changed:
            tmp = ROOT / (key + '.tmp')
            tmp.write_text(body['text'], encoding='ascii')
            os.replace(tmp, ROOT / (key + '.txt'))
        return dict(info=library()[key], count=len(groups[key]))
    if body['action'] == 'evaluate' and key == 'testing':
        folder = files[body['checkpoint']].parent
        tests = (pairs(test_set(folder)['text']) if (folder / 'tests.txt').exists()
                 else validate(data)['testing'])
        start = body['start']
        if type(start) is not int or not 0 <= start < len(tests):
            raise ValueError('Invalid test offset')
        return dict(rows=answers(files[body['checkpoint']], tests[start:start+8]), total=len(tests))
    raise ValueError('Unknown action')


def training_snapshot(version):
    data = library()
    if version != data['training']['version']:
        raise ValueError('Training file changed. Reload first.')
    text = ''.join(p + a + '\n\n' for p, a in validate(data)['training'])
    return text, data['training']['stamp']


@torch.inference_mode()
def answers(path, tests):
    state = torch.load(path, map_location='cpu', weights_only=True)
    config = ModelConfig(**state['config'])
    model = LanguageModel(config)
    model.load_state_dict(state['weights'])
    model.eval()
    allowed = torch.tensor([10, *range(32, 127)])
    results = []
    for prompt, expected in tests:
        ids = list(prompt.encode('ascii'))
        answer = ''
        for _ in range(config.context_length - len(ids) + 1):
            logits = model(torch.tensor([ids]))[0, -1, allowed]
            token = int(allowed[logits.argmax()])
            if token == 10:
                break
            answer += chr(token)
            ids.append(token)
        results.append(dict(question=prompt[3:-4], expected=expected, answer=answer,
                            correct=answer.strip() == expected))
    return results
