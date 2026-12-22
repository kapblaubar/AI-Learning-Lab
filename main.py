"""Local prompt playground. Run with .venv/bin/python main.py."""
import json
import os
import selectors
import sys
import subprocess
import portal
from passage_matches import match_passages
import knowledge
import corrections
import qa_suites
import lab_reports
from evaluate import REPORTS
from train import BASE, checkpoints, prepare, publish, run_catalog, text_title
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import lessons
import torch
from model.config import ModelConfig
from model.tokenizer import CharacterTokenizer
from model.transformer import LanguageModel

LAN_IP = '192.168.1.81'
PORT = 8765
ALLOWED_ORIGINS = {f'http://{host}:{PORT}' for host in ('127.0.0.1', 'localhost', LAN_IP)}

ROOT = Path(__file__).resolve().parent
evaluator = None
evaluating = None


def evaluation_status():
    running = evaluator is not None and evaluator.poll() is None
    failed = evaluator is not None and not running and evaluator.returncode != 0
    reports = [json.loads(p.read_text()) for p in REPORTS.glob('*.json')]
    return dict(running=running, failed=failed, checkpoint=evaluating, reports=reports)


worker = None
active = None


def training_status():
    if active is None:
        return dict(status='Idle')
    path = active / 'status.json'
    status = json.loads(path.read_text()) if path.exists() else dict(status='Starting')
    if worker.poll() is not None and status['status'] not in ('Stopped', 'Complete'):
        status.update(status='Failed', error=(active / 'worker.log').read_text()[-500:])
    return dict(status, run=active.name, settings=json.loads((active / 'settings.json').read_text()))


def training_command(body):
    global active, worker
    action = body['action']
    if action == 'diagnose':
        return corrections.diagnose(body['checkpoint'], body['question'])
    if action == 'verify-correction':
        return corrections.compare(body['checkpoint'])
    if action in ('start', 'teach', 'suite', 'correct', 'evaluate') and report_run == 'pdf' and experiment_status()['running']:
        raise ValueError('The PDF is being built. Wait for it to finish before starting a new run.')
    if action == 'evaluate':
        global evaluator, evaluating
        if evaluator and evaluator.poll() is None:
            raise ValueError('An evaluation is already running')
        evaluating = body['checkpoint']
        path = checkpoints()[evaluating]
        evaluator = subprocess.Popen([sys.executable, str(ROOT / 'evaluate.py'), str(path)])
        return evaluation_status()
    if action in ('start', 'teach', 'suite', 'correct'):
        if worker and worker.poll() is None:
            raise ValueError('A run is already active')
        qa = knowledge.training_snapshot(body['version']) if action == 'teach' else None
        if action not in ('correct', 'suite') and body['options'].get('lesson') in ('facts','reading','answers') and 'factsVersion' in body:
            if body['factsVersion'] != lessons.fact_library()['version']:
                raise ValueError('Facts changed. Refresh the page to review them before training.')
        materials = portal.snapshot(body['materials']) if 'materials' in body else None
        if action == 'suite':
            run = qa_suites.prepare(body)
        elif action == 'correct':
            run = corrections.prepare_branch(body)
        else:
            run = prepare(body['options'], qa=qa, materials=materials)
        with (run / 'worker.log').open('w') as log:
            worker = subprocess.Popen([sys.executable, str(ROOT / 'train.py'), str(run)],
                                      stdout=log, stderr=subprocess.STDOUT)
        active = run
    elif not worker or worker.poll() is not None or body['run'] != active.name:
        raise ValueError('Run is no longer active')
    elif action == 'resume':
        (active / 'pause').unlink(missing_ok=True)
    elif action in ('pause', 'stop'):
        (active / action).touch()
    else:
        raise ValueError('Unknown action')
    return training_status()


report_worker = None
report_run = None
PDF_FILE = ROOT / 'AI-Learning-Lab-reports.pdf'
PDF_PROGRESS = ROOT / '.pdf-progress.json'



def experiment_status():
    code = report_worker.poll() if report_worker else 0
    progress = lab_reports.read(PDF_PROGRESS)
    return dict(running=code is None, failed=bool(code), run=report_run,
                pdfReady=PDF_FILE.is_file(), pdfMessage=progress.get('message',''))


def experiments(body):
    global report_worker, report_run, active
    action = body['action']
    if action == 'detail':
        return lab_reports.read(lab_reports.entries('report')[body['key']])
    if any(p and p.poll() is None for p in (worker, evaluator, report_worker)):
        raise ValueError('Wait for the current training or evaluation to finish.')
    if action == 'pdf':
        publish(PDF_PROGRESS, dict(message='Checking saved steps…'))
        with (ROOT / 'report_pdf.log').open('w') as log:
            report_worker = subprocess.Popen([sys.executable, str(ROOT / 'report_pdf.py')],
                                             stdout=log, stderr=subprocess.STDOUT)
        report_run = 'pdf'
        return experiment_status()
    key = body['key']
    if action == 'evaluate':
        if key not in run_catalog(checkpoints()):
            raise ValueError('Select an available run.')
        report_worker = subprocess.Popen([sys.executable, str(ROOT / 'lab_reports.py'), key])
        report_run = key
    elif action in ('trash', 'restore'):
        lab_reports.move(body['kind'], key, action == 'restore')
        if body['kind'] == 'run' and active and active.name == key:
            active = None
    else:
        raise ValueError('Unknown experiment action')
    return experiment_status()


def private_kib():
    """Linux reports private resident pages separately from shared libraries."""
    try:
        lines = Path('/proc/self/smaps_rollup').read_text().splitlines()
    except OSError:
        return None
    values = [int(line.split()[1]) for line in lines
              if line.startswith(('Private_Clean:', 'Private_Dirty:'))]
    return sum(values) if len(values) == 2 else None


STARTUP_KIB = private_kib()


def inspection_bytes(steps):
    """Estimate retained Python objects once each, including nested lists."""
    seen = set()

    def measure(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        size = sys.getsizeof(obj)
        if isinstance(obj, dict):
            size += sum(measure(value) for value in obj.values())
        elif isinstance(obj, list):
            size += sum(measure(item) for item in obj)
        return size

    return measure(steps)


@torch.inference_mode()
def generate(checkpoint, prompt, count, temperature, comparison='if.txt', continuation=''):
    if not prompt or len(prompt) > 10000 or not 1 <= count <= 512 or not 0 <= temperature <= 2:
        raise ValueError('Check prompt length, character count and temperature.')
    before = private_kib()
    start_time = time.perf_counter()
    cpu_start = time.process_time()
    files = checkpoints()
    checkpoint_path = files[checkpoint]
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = ModelConfig(**state['config'])
    tokenizer = CharacterTokenizer(config)
    model = LanguageModel(config)
    model.load_state_dict(state['weights'])
    model.eval()
    del state
    loaded = private_kib()
    samples = [loaded]
    ids = tokenizer.encode(prompt)
    # Keep the initial checkpoint readable by excluding control codes
    # except newline. Zero temperature always picks the highest score.
    allowed = torch.tensor([10, *range(32, 127)])
    # Compare by offset only when the prompt identifies one passage.
    sources = {p.name: p for p in (ROOT / 'data').glob('*.txt')}
    reference = None
    match = 'none'
    if comparison == 'custom':
        if not continuation or any(c != '\n' and not 32 <= ord(c) <= 126 for c in continuation):
            raise ValueError('Enter the expected continuation using plain ASCII text.')
        reference = continuation[:count]
        match = 'unique'
    elif comparison:
        source = sources[comparison].read_text(encoding='ascii')
        start = source.find(prompt)
        match = 'missing' if start < 0 else 'ambiguous'
        if start >= 0 and start == source.rfind(prompt):
            offset = start + len(prompt)
            reference = source[offset:offset + count]
            match = 'unique'

    steps = []
    metadata = dict(config=vars(config), temperature=temperature,
                 parameters=sum(p.numel() for p in model.parameters()))
    # Replay the same random draws later without changing the next request.
    rng = torch.get_rng_state()
    loop_start = time.perf_counter()
    for i in range(count):
        window = torch.tensor([ids[-config.context_length:]])
        # Capture the actual forward pass before sampling. Clicking a character
        # never resamples the continuation, even at nonzero temperature.
        trace = dict(ids=window[0].tolist())
        scores = model(window, trace=trace)[0, -1, allowed]
        probs = (scores / (temperature or 1)).softmax(0)
        choice = int(torch.multinomial(probs, 1).item() if temperature else scores.argmax())
        selected = int(allowed[choice])
        trace.update(selected=selected, weights=model.readout.weight[selected].tolist(),
                     bias=model.readout.bias[selected].item(), score=scores[choice].item(),
                     probability=probs[choice].item(), candidates=len(allowed),
                     log_total=torch.logsumexp(scores / (temperature or 1), 0).item())
        ids.append(selected)
        if i == 0:
            first = time.perf_counter() - start_time
        expected = reference[i] if reference and i < len(reference) else None
        # Include the sampled and reference characters even outside the top five.
        ranking = probs.argsort(descending=True).tolist()
        chars = [chr(int(allowed[j])) for j in ranking]
        rows = [[char, float(probs[j]), rank]
                for rank, (char, j) in enumerate(zip(chars, ranking), 1)
                if rank <= 5 or char == expected or j == choice]
        steps.append(dict(trace=trace, expected=expected, rows=rows))
        if i == 0 or (i + 1) % 16 == 0:
            samples.append(private_kib())
    after = private_kib()
    samples.append(after)
    loop_time = time.perf_counter() - loop_start
    # HTTPServer handles one request at a time. Process time includes all
    # lab threads, while elapsed time also includes waits for CPU or disk.
    cpu = time.process_time() - cpu_start
    elapsed = time.perf_counter() - start_time
    # Use the same window at every step, even for stochastic generation.
    # Repeat sampling and memory probes, but omit trace capture and ranking.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(rng)
        replay_start = time.perf_counter()
        replay_ids = ids[:-count]
        for i in range(count):
            window = torch.tensor([replay_ids[-config.context_length:]])
            scores = model(window)[0, -1, allowed]
            probs = (scores / (temperature or 1)).softmax(0)
            choice = int(torch.multinomial(probs, 1).item() if temperature else scores.argmax())
            replay_ids.append(int(allowed[choice]))
            if i == 0 or (i + 1) % 16 == 0:
                private_kib()
        private_kib()
        replay_time = time.perf_counter() - replay_start
    parts = [('Embeddings', model.embeddings)]
    parts.extend((f'Block {i}', block) for i, block in enumerate(model.blocks, 1))
    parts.append(('Output layer', model.readout))
    weights = {name: sum(p.numel() * p.element_size() for p in part.parameters())
               for name, part in parts}
    usage = dict(checkpoint_bytes=checkpoint_path.stat().st_size,
                 pid=os.getpid(), elapsed=elapsed, cpu=cpu, first=first,
                 startup=STARTUP_KIB, before=before, loaded=loaded, after=after,
                 peak=max(samples) if None not in samples else None,
                 trace_bytes=inspection_bytes(steps), weights=weights,
                 traced=loop_time, replay=replay_time if replay_ids == ids else None,
                 threads=torch.get_num_threads())
    output = tokenizer.decode(ids[-count:])
    matches = match_passages(checkpoint, prompt, output, files, run_catalog(files),
                             {text_title(name): path.read_text('ascii')
                              for name, path in sources.items()})
    return dict(usage=usage, output=output, matches=matches, steps=steps, metadata=metadata,
                match=match)


class Playground(BaseHTTPRequestHandler):
    def reply(self, body, status=200, mime='application/json'):
        data = (body if mime == 'text/html' else json.dumps(body)).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def lab_page(self, filename):
        page = (ROOT / filename).read_text()
        navigation = (ROOT / 'navigation.html').read_text()
        self.reply(page.replace('<!-- navigation -->', navigation), mime='text/html')

    def do_GET(self):
        if self.path in ('/', '/training'):
            self.lab_page('portal.html')
        elif self.path == '/map-data':
            self.reply(dict(runs=portal.catalog(), job=experiment_status()))
        elif self.path == '/materials':
            self.reply(portal.materials())
        elif self.path == '/models':
            self.reply(list(checkpoints()))
        elif self.path == '/experiments':
            self.reply((ROOT / 'experiments.html').read_text(), mime='text/html')
        elif self.path == '/reports.pdf':
            if not PDF_FILE.is_file():
                return self.send_error(404)
            data = PDF_FILE.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'application/pdf')
            self.send_header('Content-Disposition', 'attachment; filename="AI-Learning-Lab-reports.pdf"')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)
        elif self.path == '/experiment-data':
            self.reply(dict(lab_reports.overview(), job=experiment_status()))
        elif self.path == '/experiment-status':
            self.reply(experiment_status())
        elif self.path == '/knowledge':
            self.reply((ROOT / 'knowledge.html').read_text(), mime='text/html')
        elif self.path == '/library':
            self.reply(knowledge.library())
        elif self.path == '/course':
            self.reply((ROOT / 'training.html').read_text(), mime='text/html')
        elif self.path == '/evaluation':
            self.reply((ROOT / 'evaluation.html').read_text(), mime='text/html')
        elif self.path == '/evaluations':
            self.reply(evaluation_status())
        elif self.path == '/status':
            self.reply(training_status())
        elif self.path == '/settings':
            files = checkpoints()
            texts = sorted(p.name for p in (ROOT / 'data').glob('*.txt'))
            runs = run_catalog(files)
            for key, run in runs.items():
                if run['lesson']:
                    path = ROOT / 'checkpoints' / key / 'status.json'
                    saved = json.loads(path.read_text()) if path.exists() else {}
                    run['finished'] = saved.get('step') if saved.get('status') == 'Complete' else None
                    run['target'] = saved.get('target')
            last_qa = max((path.stat().st_mtime for path in files.values()
                           if 'Knowledge Lab' in runs[path.parent.name]['texts']), default=None)
            self.reply(dict(facts=lessons.fact_library(), lessons=lessons.TITLES, lastQA=last_qa, base=BASE, texts=texts, titles={n: text_title(n) for n in texts},
                            models=list(files), runs=runs))
        elif self.path == '/playground':
            self.lab_page('index.html')
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if self.path in ('/map-data', '/training', '/suites', '/library', '/experiment-data', '/facts') and 0 < size <= 2000000:
                if (self.headers.get('Content-Type') != 'application/json' or
                        self.headers.get('Origin') not in ALLOWED_ORIGINS):
                    return self.send_error(403)
                body = json.loads(self.rfile.read(size))
                if self.path == '/map-data':
                    global active
                    if body['action'] in ('preview','delete') and any(
                            p and p.poll() is None for p in (worker, evaluator, report_worker)):
                        raise ValueError('Wait for training, testing and report jobs to finish.')
                    result = portal.manage(body)
                    if active and not active.exists():
                        active = None
                    return self.reply(result)
                if self.path == '/suites':
                    return self.reply(qa_suites.command(body))
                if self.path == '/facts':
                    return self.reply(lessons.save_facts(body))
                if self.path == '/experiment-data':
                    return self.reply(experiments(body))
                if self.path == '/library':
                    return self.reply(knowledge.command(body, checkpoints()))
                return self.reply(training_command(body))
            if self.path != '/generate' or not 0 < size <= 65536:
                raise ValueError('Invalid request')
            self.reply(generate(**json.loads(self.rfile.read(size))))
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            self.reply(dict(error=str(error)), 400)


if __name__ == '__main__':
    torch.set_num_threads(1)
    # Keep requests serialized across both addresses for shared model state.
    with selectors.DefaultSelector() as listeners:
        for host in ('127.0.0.1', LAN_IP):
            try:
                server = HTTPServer((host, PORT), Playground)
            except OSError as error:
                if host != LAN_IP:
                    raise
                print(f'LAN access unavailable: {error}', file=sys.stderr)
                continue
            listeners.register(server, selectors.EVENT_READ)
            print(f'Open http://{host}:{PORT}', flush=True)
        while True:
            for key, _ in listeners.select():
                key.fileobj.handle_request()
