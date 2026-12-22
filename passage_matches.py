"""Locate exact spans in the saved training history of one checkpoint."""

MIN_LENGTH = 12


def match_passages(checkpoint, prompt, output, files, runs, poems):
    sources, missing, seen = [], [], set()
    while checkpoint:
        key = checkpoint.split('/')[0]
        if key in seen or key not in runs:
            missing.append(key)
            break
        seen.add(key)
        run = runs[key]
        directory = files.get(checkpoint)
        if directory is None:
            directory = next(path for path in files.values() if path.parent.name == key)
        for filename in ('review.txt', 'corpus.txt'):
            path = directory.parent / filename
            if filename == 'review.txt' and run.get('lesson') != 'answers' and not path.exists():
                continue
            try:
                text = path.read_text('ascii')
            except (OSError, UnicodeError):
                missing.append(run['name'] + ' / ' + filename)
                continue
            sources.append((run['name'], filename, text))
        checkpoint = run['parent']

    # Include enough prompt context to identify a continuation, never a prompt alone.
    prefix = prompt[-128:]
    text = prefix + output
    spans = []
    start = max(0, len(prefix) - MIN_LENGTH + 1)
    while start + MIN_LENGTH <= len(text):
        end = start + MIN_LENGTH
        if text[start].isspace() or not any(text[start:end] in s for _, _, s in sources):
            start += 1
            continue
        # Exact prefix membership is monotone, so binary search for the longest span.
        high = len(text)
        while end < high:
            mid = (end + high + 1) // 2
            if any(text[start:mid] in s for _, _, s in sources):
                end = mid
            else:
                high = mid - 1
        while start > 0 and start <= len(prefix) and any(
                text[start-1:end] in s for _, _, s in sources):
            start -= 1
        phrase = text[start:end]
        hits = [dict(lesson=name, file=filename, count=count)
                for name, filename, source in reversed(sources)
                if (count := source.count(phrase))]
        spans.append(dict(start=start-len(prefix), end=end-len(prefix), hits=hits,
                          poems=[name for name, poem in poems.items() if phrase in poem]))
        start = end
    return dict(spans=spans, missing=missing, minimum=MIN_LENGTH, searched=len(sources))
