# AI Learning Lab

Learn how a language model works by training a small Transformer from
scratch on your CPU. Use the browser to inspect its next prediction,
branch from a saved model, and test whether it can answer a familiar
question in unfamiliar words. The lab runs locally with Python and PyTorch.

[Setup](#run-the-lab) · [First experiment](#first-experiment) ·
[Network access](NETWORK.md) · [Q&A tests](#reusable-qa-regression-tests) ·
[Reading the code](#reading-the-code)

## What can one extra space change?

In the [Washington geography experiment](SESSION-2026-12-24.md), both
models answered all 77 practiced questions correctly. Adding a space after
the first word changed the scores dramatically.

| Exact matches | Original training text | Expanded training text |
| --- | ---: | ---: |
| Practiced questions | 77/77 | 77/77 |
| One extra space | 22/77 | 35/77 |
| New phrasings | 0/15 | 5/15 |

[Compare the actual answers](washington-experiment-A.csv). The expanded
model answered “What county is Seattle in?” with “King County.” With two
spaces after “What” it answered “Canada.” This small experiment changed
both the amount and the mix of training text, so it cannot tell us which
change helped.

**What comes with a clone?** You get the code, sample poems, Q&A sets,
and saved reports. Trained weights and locally imported documents stay
on the original computer. Train a model to generate new predictions.
The saved results let you explore earlier experiments without training.

## Run the lab

On Ubuntu, start with Git, Python 3 and the matching Python venv package.
If you already have the repository, skip the first two commands and open
a terminal in the project directory. The saved
experiments used Python 3.10 and PyTorch 2.14.1+cpu.

```bash
git clone https://github.com/kapblaubar/AI-Learning-Lab.git
cd AI-Learning-Lab
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
```

**Before starting**, check [network access](NETWORK.md). The server has
no login. It also listens on `192.168.1.81:8765` if that address is available
on your computer. Anyone who can connect can read documents, start training
and delete runs.

Start the server from the project directory.

```bash
.venv/bin/python main.py
```

Open [the local lab](http://127.0.0.1:8765). Stop it with Ctrl+C.
To train from the terminal, running `.venv/bin/python train.py` starts a
fresh training run in a new timestamped directory. Refocus Interact to
discover new checkpoints. Training saves model weights, optimizer state, CPU random state and step
number alongside the architecture configuration.

## First experiment

1. Open [Training Lab](http://127.0.0.1:8765/course) and choose
   **Restore original If— settings**. Start training with the defaults.
2. In [Interact](http://127.0.0.1:8765/playground), select your run at
   step 100. Enter `If you can keep`, set temperature to zero and generate
   120 characters.
3. Repeat at step 2,000. Select *If—* for comparison and use **First
   difference** to see which character the model chose. How much of the
   poem can it reproduce before the first mistake?

For more detail, see [training settings](#train-from-the-original-poem-in-your-browser)
and [how evaluation works](#evaluate-a-checkpoint).

The 32 lines in [If—](data/if.txt) come from Kipling’s
[Rewards and Fairies](https://www.gutenberg.org/ebooks/556).
The training copy uses ASCII punctuation.

## Reading the code

| Question | Start here |
| --- | --- |
| How does text become numbers? | [Character tokenizer](model/tokenizer.py) |
| How does the model use earlier characters? | [Transformer](model/transformer.py) and [attention](model/attention.py) |
| How are weights updated and saved? | [Training loop](train.py) |
| How are predictions scored? | [Text evaluation](evaluate.py) and [Q&A tests](qa_suites.py) |

## User guide

Open the [portal user guide](http://127.0.0.1:8765/#guide) for a first experiment,
model selection, branching, test scores and storage controls. These are custom
GPT-style, decoder-only Transformers trained from scratch. Version 0.1 has
37,568 trainable parameters and version 0.2 has 840,320. Both predict one
ASCII character at a time using up to 128 characters of context. The numbers
identify lab architectures and have no corresponding OpenAI GPT release.

## Model map

The metro line connects five stations. **Models** opens the map. **Train**
starts with **Train Materials** for text training. Continue with **Teach Q&A** using a trained checkpoint. Open **Knowledge Library** anytime to manage source texts. **Tests** includes Quick test,
Regression tests and Results. **Interact** continues prompts and lets you
inspect predictions. **Guides** opens the user and learning guides.

Open [Model map](http://127.0.0.1:8765/) and select a station and saved step.
**Train**, **Test** and **Interact** use the selected checkpoint. Choose **Create new model** at the top of the Models map to open initial training with fresh weights. Only **Start training** launches a new run. The original
[guided course](http://127.0.0.1:8765/course) and
[Interact](http://127.0.0.1:8765/playground) remain available.

Use **Library** for facts, question sets and ASCII documents. Import plain
text or paste it, name its collection, and save. Built-in texts can be
copied for editing. In **Train**, select one or more texts totaling more
than 128 characters or choose a course lesson. The run stores a snapshot
of the selected text and its source versions. **Test** tries prompts or
scores the run. **Results** compares individual steps.

Archiving hides a branch on the map. Use **Show archived** to restore it.
Under **Manage disk space**, preview permanent removal of one station, its
whole branch, or intermediate checkpoints. Trim one model or include all descendants, even archived ones. Each model keeps branch points, its latest step and historical report scores. Deleting only a parent leaves
its children under **Parent unavailable**. Library originals, Git history,
Trash and saved PDF exports remain. Sizes count file contents before deletion.

New documents are ignored by Git, but run snapshots and reports can include
their contents. Review changes before committing or sharing.

## Two experiments

- Select Untrained, enter `keep` and choose Next character. Inspect dimension 1.
  The first residual row for the final p has mean approximately 0.00069557.
- Select 2,000 steps, temperature zero and enter `If you can keep`. Generate
  120 characters and select First difference. Prediction 7 chose a over h in
  the original run. At zero the displayed probabilities use temperature 1
  and generation chooses the largest score. Poem comparisons require a unique
  exact prompt match. Insertions and deletions can shift all later comparisons.

## Lab resources & performance

Expand this section below the prediction inspector after generation.
Choosing another character displays its stored trace and keeps the same run totals.

### Memory

Linux reports this server's private resident memory through
`/proc/self/smaps_rollup`. The lab adds Private_Clean and Private_Dirty.
Shared pages, other processes and the browser are excluded. Missing counters
appear as Unavailable. One MiB is 1,024 KiB.

| Reading | When it is taken |
| --- | --- |
| Startup | Once after Python, PyTorch and model imports, before serving requests |
| Before loading | Each request before reading the checkpoint |
| Model loaded | After copying the weights and releasing the checkpoint dictionary |
| Sampled peak | Highest reading at model load, after the first character, every 16 characters and at completion |
| Generation finished | Before the comparison replay, with model and trace still live |

Brief peaks between samples can be missed. Python and PyTorch reuse allocations.
A later run may show little change even when it stores many predictions.
The 37,568 float32 parameters occupy 146.75 KiB for one copy.
The component table excludes buffers, temporary tensors and interpreter overhead.
Do not add weight or trace sizes to the process readings.

### Timing and inspector cost

CPU time counts all threads of the serial Python server during checkpoint loading
and traced generation. Average CPU is 100 times CPU time divided by elapsed time.
100% represents one CPU core. Other programs can affect elapsed time. PyTorch
uses one intra-operation thread. No CPU affinity or memory cap is imposed.
First-character latency includes loading. Throughput includes loading and sampling.
These measurements exclude the replay, size estimation, JSON serialization,
network transfer and browser rendering.

Every generation also runs a second pass without tracing or probability ranking.
Both timed loops include the same memory probes and exclude loading. The replay
restores the initial sampling state and preserves the generator state for the next
request. The comparison is unavailable if the output differs. Replay adds waiting
time even when the panel is closed. Cache warming and scheduling can make the
time difference negative. Compare several runs of the same prompt and length.

Saved prediction data estimates the Python objects retained in the steps list.
It uses recursive sys.getsizeof with duplicate identities counted once and
dictionary keys omitted. Shared scalar objects may be included. This estimate
excludes temporary work, allocator overhead and browser storage.

## Train from the original poem in your browser

1. Start the server and open [Training Lab](http://127.0.0.1:8765/course)
   in a new tab. No checkpoint is required to start.
2. Choose **Restore original If— settings**. Check that the starting model
   is New model, seed 42, and only If— is checked. The defaults are 2,000
   steps, AdamW learning rate 0.003, eight passages per batch and saves
   every 500 steps. The original corpus has 1,464 ASCII characters.
3. Press **Start training** once. Watch batch loss and the separate worker's
   CPU and private memory. Pause keeps the worker in memory. Resume continues
   it. Stop and save finishes the current step and preserves a checkpoint.
   Leave the server running. Reopening the tab reconnects to that server's run.
4. Switch back to Interact. Its menu refreshes on focus and preserves
   the prior selection. Select the new timestamp and step. Try the experiments
   above. The original 2,000-step run ended with batch loss about 0.0723.
   This measures performance on sampled training passages, not unseen text.

Fresh runs save at step 0, step 100 if reached, the chosen interval and
the final step. Defaults add a 1,500-step checkpoint to the original five.
The terminal command uses the same defaults. The browser manages one worker
at a time. The server and worker each use one PyTorch intra-operation thread.
Closing the tab leaves training running. Restarting the server loses the
connection to an existing worker, so stop and save before a server restart.

### Continue or change material

Select **Continue a saved model**, choose a model and a checkpoint, then enter the number of additional
steps. For example, 2,000 plus 3,000 ends at 5,000 in a new directory.
Original 20261217-133441 checkpoints restore weights only. New runs restore
AdamW and PyTorch CPU random state too, and use the learning rate you enter.
Keep the same rate, batch size and corpus to reproduce an uninterrupted run.
To change material, place ASCII .txt files in data, refresh Training Lab and
check one or more. Files are joined with a newline in displayed order.
Both If— and Gunga Din are available. The comparison text in Interact is separate from your model selection.

Each run under checkpoints has a corpus.txt snapshot, settings.json with the
corpus SHA-256, source checkpoint, versions and settings, status.json with
progress and sampled loss, and numbered model files. Browser runs also log
to worker.log. Preserve the original corpus and model code. Exact numerical
reproduction depends on the software and CPU environment.

The Model size section shows the selected .pt file size on disk separately
from the raw parameter total. Training state can increase the file size
even when two checkpoints have identical model weights. For repeatable
comparisons use the same prompt and temperature zero.

## Evaluate a checkpoint

Open [Model evaluation](http://127.0.0.1:8765/evaluation) in its own tab.
Finishing a run or using Stop and save automatically scores its last checkpoint
after saving. Training time excludes scoring. For intermediate or older steps,
choose a checkpoint and press **Evaluate checkpoint**. This reads the weights
without updating them. Reports live in evaluations/ and rerunning replaces
that checkpoint's report. Each current data/*.txt file gets a separate score,
even if training used other texts. Compare the same filename and content hash.

The first character is supplied. Each subsequent prediction receives up to
128 correct preceding characters. Greedy choices use Interact’s printable
ASCII and newline filter. Accuracy counts correct guesses and longest streak
counts consecutive hits, including spaces and line breaks. Exact lines count
nonblank lines with no errors in their text, given the correct preceding
passage. The first line gets the initial character for free. Line endings do
not count toward line accuracy. Loss is mean cross-entropy in nats over the
full vocabulary with no temperature scaling.

The opening streak starts after the first 15 characters (or fewer for short
texts). Until the first wrong guess, greedy generation sees the same history
as the true text. After a mistake the full-text test restores the true prefix,
while ordinary generation continues from its mistake. Scores on a training
poem measure recall. For generalization, evaluate a separate unseen text.

## Gunga Din

`data/gunga_din.txt` contains the five stanzas of Kipling’s *Gunga Din*
from [Project Gutenberg’s Barrack-room Ballads](https://www.gutenberg.org/ebooks/2819).
As with If—, the training file omits the title and indentation, uses ASCII
punctuation and retains the original line and stanza breaks. Refresh Training
Lab to see both files. Only If— is selected by default.

## Name a run and continue it

The Training Lab asks you to choose a starting point. Pick New model from
scratch for fresh weights, or Continue a saved model for an existing checkpoint.
Enter a new run name or leave it blank to use the selected texts. Names appear
in Interact, training controls and evaluation results. Checkpoint files
still use timestamped paths. Selecting a comparison poem in Interact
changes the reference for highlighting and leaves the model unchanged.

For the forgetting experiment, first train on *If—* for 2,500 steps.
Continue from that checkpoint for 2,000 additional steps. Select
Gunga Din only, name the run “If then Gunga Din” and check that the preview
shows step 2500 to 4500 before submitting. The Continue training link in Interact
preselects its checkpoint. Change the material
for a different experiment.

## Knowledge Lab

Open [Knowledge Lab](http://127.0.0.1:8765/knowledge) to edit
`knowledge/training.txt` and `knowledge/testing.txt`. Each question starts
with `Q:` and its answer starts on the next line with `A:`. Use ASCII.
The normalized pair must fit 128 characters including both prefixes and
the intervening newline. Blank lines separate examples for readability.
Load file replaces the editor contents and Save writes them to disk.
Validation rejects duplicate questions across the two saved sets, ignoring
case. Check paraphrases and factual overlap manually.

Choose a checkpoint and evaluate before training for a baseline. Training
snapshots the training pairs in a new run, sampling eight per step. Only
the answer and its terminating newline contribute to loss. Test questions
are never sampled from the test file. Evaluation generates greedily from
the question and answer prefix, then compares the stripped output to the
reference including case and punctuation. Inspect alternate answers by hand.
The starter set includes fictional people, patterned drills and general
facts. Story questions probe transfer and include material the poetry
checkpoints have never seen.

The LAN server has no login. Anyone who can reach it can edit the shared
library and start training. Use it on a trusted network.

## Experiment reports and cleanup

Open [Experiment reports](http://127.0.0.1:8765/experiments) to score every
saved checkpoint in a run. Select two reports to overlay their graphs.
Training counts use the run's original Q/A snapshot. The test set is read
when evaluation starts. Reports in lab_reports/ include generated test
answers and dataset hashes. Quick tests in Knowledge Lab remain temporary.
Only runs with a Q/A snapshot have training question scores.

Under Manage runs and reports, move a complete run, a saved experiment
report, or an individual poem evaluation to Trash. These are independent.
Move dependent branches first. Restore parent runs before their children.
Trash is stored in .lab-trash/ on the same disk, so moving items there
cleans up menus without freeing storage. Refresh other open tabs after changes.

## Train a model with the four lessons

Open [Train a model](http://127.0.0.1:8765/course), select **New model**,
**Version 0.2** and **1. English**, then click **Start training**.
After each completed lesson, choose **Continue to** and click **Start training**
again. You can also choose **Continue a saved model**, select its last saved
step and choose the next lesson. Continuing always uses the saved architecture.

Version 0.2 uses four blocks, four heads and 128 embedding dimensions. The
portal suggests 5,000 steps per lesson, batches of 32 and a learning rate
of 0.0005. These are experimental CPU settings. Shorten a run under
**Training settings** if needed. Version 0.1 remains available, including
**Choose poems only** and the original If— settings.

The generated English exercises, facts and four original stories live in
lessons.py. Later reading lessons include earlier material. Lesson 4 adds
24 training prompts and 12 separate tests to the saved library in a new
run folder. It reviews reading every fifth update. The editors still show
the original library. **Test answers** and **Results** use the lesson 4
test snapshot for models from that run. Select the run and **Create report**
in Results. Compare models on identical test sets. For a controlled comparison
with the original 30 tests, use **Questions & answers** to train on the
original saved questions instead of selecting lesson 4.

## Export all reports

Open [Results](http://127.0.0.1:8765/experiments) and click **Export all
reports to PDF**. The export includes all reports outside Trash, even when
several reports cover the same run. A run with uncovered checkpoints gets a
new report using its saved lesson tests or, if absent, today's test library.
The report dates and dataset IDs identify how the scores were obtained.
No model is retrained. Logged losses include intermediate steps for which no
model was saved. The lab cannot reconstruct answers for those steps.

The first export can take several minutes. If you close the tab, return to
Results and click **Download latest PDF**. Re-export after creating or
removing reports. The previous export remains available until replaced.
The PDF includes model answers and may contain private training information.
It is available to users who can reach the lab server.

The export worker uses ReportLab and DejaVu Sans (Ubuntu packages
`python3-reportlab` and `fonts-dejavu-core`). Running
`.venv/bin/python report_pdf.py` while the lab is idle also writes
`AI-Learning-Lab-reports.pdf` in the project directory.

## Correct a question on the Test page

Choose a saved step, enable question formatting and generate an answer. The Test page checks the saved test list (or the current testing library if no snapshot exists), then looks for the question in available practice pairs. Related lines are keyword matches from training and review files. Seeing a fact in a passage does not establish that the model can answer a question about it.

Open **Train a correction on a new branch**. Supply a verified answer if none is saved. Enter 1–12 alternative questions, one per line, all with that same answer. The Gunga Din location example includes three editable suggestions. Other questions need your own paraphrases. The lab excludes the original wording and other test questions from new practice, ignoring case and punctuation. Earlier training may already have included the original. Since the correction targets a known test failure, use fresh questions as well when measuring generalization.

**Train and check new branch** defaults to Balanced correction with 30 updates with a batch size of 8 and learning rate of 0.0001. It mixes in up to 24 earlier Q&A pairs with other answers. Without earlier Q&A examples the branch can learn to repeat a single answer. The original weights and library are preserved. The training process saves the starting point and every tenth update. Allow time for the final poem evaluation.

Compare the original answer, paraphrases and up to three practice checks. Reopen **Check correction results** on a saved correction branch to repeat the comparison. Use **Score all steps** to check the wider test set and both poems. Compare individual answers too. In a disposable trial starting at the 20,000-step course checkpoint, step 20,010 answered the Gunga Din question correctly and scored 9/42 instead of 8/42, but lost a previously correct Mozart answer. Steps 20,020 and 20,030 scored 8/42.

### Choose a correction preset and compare checkpoints

In **Test**, generate a formatted answer and expand **Train a correction on a new branch**. Enter one alternative question per line. The number of alternatives determines the number of new practice questions.

| Preset | Older Q&A pairs, up to | Steps | Save interval | Rate | Batch | Poem review |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Focused correction | 4 | 20 | 5 | 0.0001 | 4 | None |
| Balanced correction | 24 | 30 | 10 | 0.0001 | 8 | None |
| Knowledge preservation | 64 | 50 | 10 | 0.00005 | 8 | Both |

Open **Adjust settings and review materials** to customize these choices. Eligible prior Q&A branches are listed newest first. Select the sources to draw from. The actual count depends on available eligible questions. With poem review enabled, every fifth update trains on a passage from the selected poem material. No preset guarantees retention.

Leave the portal open through training so it can start full scoring. To revisit a correction or resume after closing the page, select any saved step on the correction branch, open **Test** and click **Check correction results**. Use **Build before-and-after report** if scoring has not run. Full scoring can take several minutes. Preserve the starting checkpoint for comparison.

The report groups exact answers into newly correct, still correct, previously correct and missed both times. Expand any group to compare the expected and generated text. The suggested step must answer the original question correctly. Among qualifying steps, the highest score wins, with 50% weight for question accuracy and 25% for each poem’s next-character accuracy. Ties favor earlier steps. The selector lets you compare any other step with the same baseline. Trying a step changes the selection without editing model weights.

## Teach Q&A

Choose **Train → Teach Q&A** and select **New training set**. Name the set and enter questions and answers in the format below. Save the set for later or select a trained checkpoint and choose **Save and train next station**. The new branch uses only these pairs. The defaults are 10 steps, a save every 5 steps, learning rate 0.000025 and batch size 8.

## Reusable Q&A regression tests

On the Model map, choose a station and open **Regression tests**. Pick a saved test, click **Edit test** to revise it, or choose **New test**. Give it a name and enter one question and answer per pair.

```text
Q: Where did Gunga Din serve?
A: India.

Q: What was Mozart's occupation?
A: A composer.
```

Use each question once per set. Repeat a training question to check recall or try fresh wording to check generalization. Testing leaves model weights unchanged.

**Run regression test** checks the selected model against the comparison checkpoint. The previous saved step on the same station is the default when available. Use **Compare selected model with** to pick another step or test just the selected model. **Save version and run** preserves the original version and runs your edited test. Each answer is scored at zero randomness with exact matching after stripping outer spaces. Expand **Previous tests** to see older results and rerun them.

Older combined sets appear in both menus. Teach Q&A opens the training pairs and Regression tests opens the test questions. Editing either saves an independent version. Run comparisons explicitly under **Tests → Regression tests**.

Versions and history are local JSON files under knowledge/suites. They contain the questions, answers and model identifiers. Deleting a checkpoint prevents reruns with it but leaves saved results readable. Anyone with access to the lab can view these sets.

## License

The project's code and documentation are available under the [MIT License](LICENSE).
The sample poems are by Rudyard Kipling. See the source notes for
[If—](#first-experiment) and [Gunga Din](#gunga-din).
