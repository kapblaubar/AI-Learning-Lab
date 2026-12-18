"""Measure recall on local texts without updating model or optimizer state."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from model.config import ModelConfig
from model.transformer import LanguageModel

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / 'evaluations'


def summarize(text, predictions):
    # predictions[i-1] is the guess for text[i] given the true prefix.
    correct = [a == b for a, b in zip(text[1:], predictions, strict=True)]
    streak = longest = 0
    for hit in correct:
        streak = streak + 1 if hit else 0
        longest = max(streak, longest)

    # Until the first miss, greedy generation and true-prefix prediction
    # see identical characters. Thus an all-correct line is an exact rollout.
    offset = exact = lines = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip('\r\n')
        start = max(1, offset)
        end = offset + len(body)
        if body.strip() and end > start:
            lines += 1
            exact += int(all(correct[start-1:end-1]))
        offset += len(line)
    start = min(15, len(text)-1)
    misses = correct[start-1:].index(False) if False in correct[start-1:] else len(text)-start
    i = start + misses
    return dict(correct=sum(correct), total=len(correct), longest=longest,
                exact=exact, lines=lines, prompt=text[:start], continuation=misses,
                expected=text[i:i+1], predicted=predictions[i-1:i])


@torch.inference_mode()
def score(model, width, text):
    ids = torch.tensor(list(text.encode('ascii')), dtype=torch.long)
    if len(ids) < 2:
        raise ValueError('Need at least two characters')
    # The first pass uses the causal mask. Later windows shift by one,
    # resetting position IDs exactly as in the playground.
    first = min(width, len(ids)-1)
    allowed = torch.tensor([10, *range(32, 127)])
    guesses = []
    loss = 0.0

    def collect(scores, targets):
        nonlocal loss
        loss += torch.nn.functional.cross_entropy(scores, targets, reduction='sum').item()
        guesses.extend(allowed[scores[:, allowed].argmax(dim=1)].tolist())

    collect(model(ids[None, :first])[0], ids[1:first+1])
    if len(ids) > width + 1:
        windows = ids.unfold(0, width+1, 1)[1:]
        for batch in windows.split(32):
            collect(model(batch[:, :-1])[:, -1], batch[:, -1])
    return dict(summarize(text, bytes(guesses).decode('ascii')), loss=loss/(len(ids)-1))


def evaluate(path, data=ROOT / 'data', reports=REPORTS):
    torch.set_num_threads(1)
    state = torch.load(path, map_location='cpu', weights_only=True)
    config = ModelConfig(**state['config'])
    model = LanguageModel(config)
    model.load_state_dict(state['weights'])
    model.eval()
    results = []
    for source in sorted(data.glob('*.txt')):
        row = dict(text=source.name)
        try:
            text = source.read_text(encoding='ascii')
            row['sha256'] = hashlib.sha256(text.encode()).hexdigest()
            row.update(score(model, config.context_length, text))
        except (ValueError, OSError) as exc:
            row['error'] = str(exc)
        results.append(row)
    report = dict(checkpoint=f'{path.parent.name}/{path.name}', results=results)
    reports.mkdir(exist_ok=True, parents=True)
    dest = reports / f'{path.parent.name}-{path.stem}.json'
    tmp = dest.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(dest)
    return report


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]))
