# Understudy

A big LLM labels raw text. A small fine tuned model learns the same task and
replaces the big one at a fraction of the cost, but only if it matches the
big model on quality.

The example task is triage of public GitHub issues into type, priority and
component as structured JSON. Nothing in the pipeline is specific to issues:
any text plus a label schema would work.

## Status

| Phase | What | State |
| --- | --- | --- |
| 1 | Scope | done |
| 2 | Data pipeline and quality checks | done, see below |
| 3 | Labeling with the big model, hand checked eval set | done, see below |
| 4 | Fine tuning and model registry | done, see below |
| 5 | Eval gate and promotion rule | built, first run failed the gate, see below |
| 6 | Serving with shadow, canary and rollback | |
| 7 | Drift monitoring and retraining | |
| 8 | CI, results and demo | |

## Phase 2: data pipeline

An Airflow DAG turns one week of public GitHub events into clean Delta
tables, with 300 issues held out for the hand checked eval set.

```
GH Archive hourly files
   | download   save the .json.gz files to data/raw
   v
bronze/issue_events    every "issue opened" event, as it came
   | silver     drop bots, short and non ASCII text, duplicates; max 3 issues per repo
   v
silver/issues          clean issues
   | quality    8 Great Expectations checks. A failure stops the run here.
   v
gold/eval_holdout      300 issues, written once and never changed
gold/train_pool        9,700 issues from repos that are not in the holdout
```

### Run it

You need Docker Desktop. Nothing else is installed on your machine.

```bash
docker compose up --build
```

Open http://localhost:8080, switch on the `issues_pipeline` DAG and press
Trigger. The defaults load 2026-12-01 to 2026-12-07. The first run downloads
about 665 MB into `data/raw`. Each job writes its row counts to
`data/reports/<job>.json`.

Stop it with `docker compose down`. Add `-v` to also delete the Airflow database.

Every step is also a plain Python module, so it can be run without Airflow:

```bash
pip install -r requirements-dev.txt     # needs Python 3.12 and Java 17 or 21
python -m pipeline.download --start 2026-12-01 --days 7
python -m pipeline.bronze --start 2026-12-01 --days 7
python -m pipeline.silver
python -m pipeline.quality
python -m pipeline.gold
pytest
```

### Results from a real run

DAG run on 2026-12-29, started from an empty `data` folder, on a Mac with
Docker Desktop set to 11 CPUs and 8 GB of memory. The row counts are copied
from `data/reports/*.json` and the durations from the Airflow UI of that run.

| Step | Rows left | Seconds |
| --- | ---: | ---: |
| download: 168 hourly files, 665.2 MB | | 78 |
| bronze: raw events read | 812,158 | 15.7 |
| bronze: "issue opened" events kept | 20,549 | |
| silver: after dropping duplicate issue ids | 20,549 | 15.8 |
| silver: after dropping bots | 18,058 | |
| silver: after dropping empty titles and bodies under 50 characters | 17,204 | |
| silver: after dropping text under 90% ASCII | 15,114 | |
| silver: after dropping repeated title and body | 15,064 | |
| silver: after keeping at most 3 issues per repo | 13,887 | |
| quality: 8 checks run, 0 failed | 13,887 | 11.9 |
| gold: eval holdout | 300 | 12.3 |
| gold: train pool | 9,700 | |
| gold: train rows that share a repo with the holdout | 0 | |

The whole DAG run took 2 minutes 16 seconds.

The same pipeline was also run twice on a 4 CPU Linux machine. It gave the
same row counts as the Mac. The second run there reused the same 300 holdout
issues and produced the same 9,700 training issues, so a rerun is safe.

### Design choices and the reason for each

**GH Archive as the source.** It is free, public, needs no API key and has no
rate limit, and a given hour never changes, so a run can be repeated exactly.
The files are read from GH Archive's public Google Cloud Storage bucket.

**One full week of data.** Seven days in a row cover weekdays and the
weekend, so the sample is not biased toward one kind of day.

**Airflow only orchestrates.** Each task is a `python -m pipeline.<step>`
command. Airflow decides the order and shows what failed. The logic can be
tested and run without Airflow.

**The jobs run in their own virtualenv inside the Airflow image.** Airflow
pins a large set of packages. Keeping Spark and Great Expectations apart from
them means an upgrade on one side cannot break the other.

**Spark in local mode.** The data is small, so a cluster would only add cost.
The job code does not change if it is later pointed at a cluster.

**Explicit schema when reading JSON.** Spark does not have to scan 665 MB
once just to guess the types, and changes in GitHub fields we do not use
cannot break the job.

**Bronze, silver, gold layers.** Bronze is the data as it came, so a cleaning
rule can be changed and silver rebuilt without downloading again. Silver is
clean. Gold is what the next phase reads.

**Delta Lake instead of plain Parquet.** Writes are atomic, so a failed job
never leaves half a table. `replaceWhere` overwrites only the days being
loaded, which makes a rerun safe. Every write is a version, so an old state
of a table can still be read.

**Storage path is a setting.** `UNDERSTUDY_LAKE_PATH` defaults to a local
folder and can point at a cloud bucket for the demo.

**Cleaning rules as small functions.** Each rule is one function with one
test, and the job records the row count after each one. That is where the
table above comes from.

**ASCII ratio as the language filter.** It is one line of built in Spark and
needs no Python UDF. It is a rough filter: it removes text in non Latin
scripts but not French or Spanish. Phase 3 can ask the labeling model for the
language if that turns out to matter.

**At most 3 issues per repo.** Without a cap a few very active repos would
fill the dataset and the model would learn their style.

**Great Expectations as a gate before gold.** The checks repeat the promises
silver makes (unique ids, no nulls, text length, valid repo and URL). If one
fails the Airflow task fails and gold is not rebuilt, so bad data cannot
reach labeling or training.

**The eval holdout is frozen.** It is written once and later runs reuse it.
Every model version is then scored on the same 300 issues.

**No repo is on both sides of the split.** Training issues come only from
repos that are not in the holdout. Otherwise the model could score well by
remembering a repo's wording.

**Split by hash of the issue id.** It gives a shuffle that is the same on
every run and every machine.

## Phase 3: labels and the answer key

Claude Haiku labels the train pool. A person labels 150 of the 300 holdout
issues by hand, and that answer key is what every model is scored against.

```
gold/train_pool    -- submit, collect -->  gold/llm_labels   (training data)
gold/eval_holdout  -- submit, collect -->  gold/llm_labels   (the big model's score)
gold/eval_holdout  -- hand check page -->  eval/hand_labels.jsonl   (the answer key)
```

Each issue gets a `type` (bug, feature, task, question), a `priority` (high,
medium, low) and a `component` (ui, api, data, build, docs, tests, security,
performance, core). The definitions are in `labeling/schema.py`.

### Run it

It needs the `data` folder from phase 2 and Docker Desktop.

Hand check. Open http://localhost:8501 after this. Each answer is saved at
once, so you can stop and continue at any time.

```bash
docker compose up --build labeling
```

Labeling needs an [Anthropic API key](https://platform.claude.com/settings/keys)
in a file called `.env` in this folder, which git ignores:

```
ANTHROPIC_API_KEY=your-key
```

```bash
# 1. a sample of 100, to measure the real cost
docker compose run --rm labeling python -m labeling.submit --source train --limit 100 --cap-usd 0.25
docker compose run --rm labeling python -m labeling.collect

# 2. the rest of the train pool and the holdout, with a cap you choose
docker compose run --rm labeling python -m labeling.submit --source train --limit 9700 --cap-usd <cap>
docker compose run --rm labeling python -m labeling.collect
docker compose run --rm labeling python -m labeling.submit --source eval --limit 300 --cap-usd <cap>
docker compose run --rm labeling python -m labeling.collect

# 3. score the big model against the hand labels
docker compose run --rm labeling python -m labeling.compare
```

`data/reports/labeling.json` holds the tokens and the cost, and
`data/reports/labeling_compare.json` holds the scores.

### Results from a real run

Run on 2026-12-29 with Claude Haiku 5.5 through the Batch API. The numbers are
copied from `data/reports/labeling.json`. The cost is the token counts the API
returned times the listed batch price.

| | Train pool | Train pool and holdout |
| --- | ---: | ---: |
| Issues labeled | 9,700 | 10,000 |
| Usable answers | 9,700 | 10,000 |
| Marked as not English | 1,080 | 1,113 |
| Input tokens | 15,621,702 | 16,091,590 |
| Output tokens | 523,717 | 541,758 |
| Total cost | $0.912 | $0.940 |
| Cost per 1,000 issues | $0.0940 | $0.0940 |

### The big model against the hand labels

Run on 2026-12-29. 150 holdout issues were labeled by hand by one person. 12 of
them were marked as not English, which leaves 138 to compare. The numbers are
copied from `data/reports/labeling_compare.json`.

| Field | Claude Haiku picked the same value as the person |
| --- | ---: |
| type (4 choices) | 87.7% |
| priority (3 choices) | 79.7% |
| component (9 choices) | 68.1% |
| all three at once | 50.0% |

These numbers are the bar for the small model. It does not have to reach
100%. It has to score as well as the big model does on the same answer key.

One warning about priority. Counted from `eval/hand_labels.jsonl`, the person
chose medium for 122 of the 138 issues (88.4%). A model that always answers
medium would score 88.4% on priority, above the big model's 79.7%. Priority
accuracy alone therefore says little, and the eval gate in phase 5 has to
compare against that baseline. For type the most common answer covers 39.9%
of the issues and for component 24.6%, so those two scores are meaningful.

The prompt was not changed after these scores were seen. Tuning it on the
holdout would make the holdout an unfair test.

### Design choices and the reason for each

**Batch API.** Labeling is not urgent, and a batch costs half the normal
price. Sending and collecting are separate commands, so the laptop can be
closed while a batch runs.

**Structured outputs.** The API makes the answer follow a JSON schema with a
fixed list of values, so there is no free text to clean up. The code still
checks every answer before it saves it.

**One set of definitions.** The prompt and the hand check page are built from
the same dictionaries. If the two followed different rules, the score would
measure the wording instead of the model.

**The hand check is blind.** The page does not show the big model's answer.
A suggestion pulls people toward it, and the answer key would then favor the
big model.

**150 issues are checked by hand, not all 300.** Careful answers on fewer
issues are worth more than rushed answers on all of them. The issues are in
random order, so the first 150 are a fair sample. The price is precision: at
80% accuracy, the 95% margin is about 6 points instead of about 5.

**The original GitHub labels are not used.** Neither the model nor the person
sees them. They differ from repo to repo and would give the answer away.

**The cost is measured, then capped.** Every answer is stored with its tokens
and cost, including refused ones, because they were paid for too. The first
batch can hold at most 100 issues. After that `submit` multiplies the
measured cost per issue by the batch size and stops if the total would pass
the cap. The forecast is only a guard. Reported costs use the token counts
the API returned and the listed price.

**A rerun never pays twice.** Issues that have a label are skipped, and a new
batch cannot be sent while another one is waiting.

**The prompt has a version.** Changing the prompt means changing the version,
and labels from an older version are then not mixed in.

**The model flags the language.** This closes the gap left by the ASCII
filter in phase 2. Issues that are not in English can be dropped before
training.

**No Spark here.** The tables are small, and the `deltalake` library reads
and writes the same Delta format without Java. The image is smaller and
starts faster.

**The answer key is in git.** It is the only data in the project that cannot
be rebuilt by running code. It holds issue ids and labels, not issue text.

## Phase 4: fine tuning and model registry

A small open model, Qwen2.5 1.5B Instruct, learns to give the big model's
answers. Training runs on a free Kaggle GPU, everything else on this machine.

```
gold/train_pool + gold/llm_labels
   | export      drop non English issues, keep one repo in ten for validation
   v
data/training/dataset
   | upload, start      private Kaggle dataset, private job on a free T4
   v
QLoRA training on Kaggle      scored before and after training
   | fetch
   v
data/training/runs/<run>
   | register
   v
MLflow      settings, loss curves, scores, and the adapter as "candidate"
```

### Run it

It needs the labels from phase 3 and a [Kaggle](https://www.kaggle.com)
account with a verified phone number, which Kaggle asks for before it gives a
GPU. Create a token on the
[Kaggle API settings page](https://www.kaggle.com/settings/api) and add it to
the `.env` file:

```
KAGGLE_API_TOKEN=your-token
```

```bash
# 1. build the training files and send them to Kaggle
docker compose run --rm labeling python -m training.export
docker compose run --rm training python -m training.kaggle_job upload

# 2. a smoke test on 32 issues, to catch setup problems early
docker compose run --rm training python -m training.kaggle_job start --smoke-test
docker compose run --rm training python -m training.kaggle_job fetch --run smoke-1

# 3. the real run. The laptop can be closed while it runs.
docker compose run --rm training python -m training.kaggle_job start
docker compose run --rm training python -m training.kaggle_job fetch --run run-1

# 4. log it in MLflow and register the model
docker compose run --rm training python -m training.register --run run-1
```

If Kaggle keeps the job in its queue, `training/colab.ipynb` runs the same script
on a free Colab T4. It needs the three files from `data/training/dataset` in
Google Drive, and it leaves the run there. Put the downloaded `run-1` folder in
`data/training/runs`, then go on with step 4.

`fetch` prints the status and only downloads once the job has ended. MLflow is
at http://localhost:5001.

### Results from a real run

Run on 2026-12-29 on a free Colab T4: 7,770 training issues, 850 validation
issues, 2 epochs, 972 steps. The numbers are copied from the run's
`metrics.json`. They show how often an answer matches the big model's label on
the validation issues.

| | Always the most common answer | Before training | After training |
| --- | ---: | ---: | ---: |
| type (4 choices) | 36.9% | 54.2% | 87.3% |
| priority (3 choices) | 68.1% | 16.1% | 79.1% |
| component (9 choices) | 31.9% | 21.6% | 74.1% |
| all three at once | 9.5% | 2.0% | 52.7% |
| valid JSON | | 99.4% | 100.0% |

Training took 1 hour 55 minutes, including four checks on the validation
issues. It used at most 6.0 GB of GPU memory and cost nothing.

Before training the model called almost everything high priority: it found
98.4% of the high priority issues, but only 0.3% of the medium ones.

The weak spot is questions. The trained model found 3 of the 13 in the
validation set, and the untrained one found 6. There were only 188 questions
to learn from, and 13 are too few for a reliable score.

These numbers cannot be compared with the phase 3 table. That one is measured
against a person on other issues, this one against the big model.

### Design choices and the reason for each

**Qwen2.5 1.5B Instruct.** It has an Apache 2.0 license, it is small enough
for a cheap GPU, it already follows instructions, and it has no thinking mode
that would add tokens to every answer.

**QLoRA instead of full fine tuning.** The base model is loaded in 4 bits and
stays frozen. Only small extra matrices, the adapter, are trained. That fits
on a free 16 GB GPU, and every new version is a small file instead of a whole
model.

**A free Kaggle T4.** A Mac without an NVIDIA GPU cannot run this 4 bit
training well. Kaggle is free and can be started from the command line, so
training is a repeatable command and not a notebook clicked by hand.

**Colab as the backup.** Free GPUs come with queues and lost sessions. The
script only reads and writes folders, so it runs in both places unchanged. A
checkpoint is saved after every quarter of the training, and a lost session
continues from there.

**fp16, not bf16.** A T4 has no hardware support for bf16.

**A short prompt.** The big model reads the full definitions with every issue.
The small one learns them from the examples, so its prompt only lists the
allowed values. Fewer input tokens make every request cheaper and faster.

**Only the answer counts in the loss.** The model is not trained to write
issues, only to write the JSON that follows one.

**Nothing is cut off.** The answer is at the end of each example, so a length
limit would remove exactly the part to learn. Phase 2 already limits the text.

**Validation is split by repo and comes from the train pool.** Issues from one
repo tend to look alike. The hand checked holdout is not used in this phase at
all, so it stays a fair test for phase 5.

**Three scores for every run.** The untrained model shows what training added.
Always giving the most common answer shows what a model that learned nothing
would score. Both are needed to read the third number, the trained model.

**These scores measure agreement with the big model, not the truth.** The
validation labels come from the big model, mistakes included. The comparison
with the hand labels is the job of phase 5.

**Recall for every class.** Only 233 of the 9,700 train pool labels are
questions. A model could ignore that class and accuracy would hardly move.

**Runs are logged after they finish.** Kaggle cannot reach an MLflow server on
a laptop, and opening the laptop to the internet or paying for a hosted server
is not worth it for one job at a time. The job writes plain files, and
`register` logs them. The price is that there are no live charts.

**Each run records the hash of its training data.** Any model version can be
traced back to the exact file it learned from.

**The registry uses aliases.** A new version is only a `candidate`. The eval
gate in phase 5 decides whether it becomes the `champion`.

## Phase 5: eval gate

The gate is the only way a model can become the `champion`. It scores the
candidate and the big model against the same hand labels and promotes the
candidate only if every check passes.

```
gold/eval_holdout + eval/hand_labels.jsonl + gold/llm_labels
   | export      the issues a person labeled, each with both labels
   v
data/gate/holdout.jsonl
   | predict     the candidate answers them on a free Colab T4
   v
data/gate/<run>/predictions.json
   | check       score both models, apply the rule
   v
MLflow      the scores, a passed or failed tag, and the "champion" alias
```

### The rule

It was written before the small model had seen a single holdout issue.

| Check | Passes when |
| --- | --- |
| Valid answers | at least 99% of the answers are JSON with allowed values |
| Close to the big model, for each field | the small model scores at most 5 points below the big model |
| Better than no model, for each field | the small model beats always giving the most common answer |

Type and component are scored with accuracy. Priority is scored with balanced
accuracy, the average of the recall for high, medium and low.

### Run it

It needs the labels from phase 3 and the registered model from phase 4.

```bash
# 1. write the holdout file
docker compose run --rm labeling python -m gate.export
```

Put `data/gate/holdout.jsonl` in the Google Drive folder `understudy/gate`,
then open `gate/colab.ipynb` in Colab and run all cells. It reads the adapter
that training left in Drive and takes a few minutes. Download
`understudy/gate/run-1/predictions.json` from Drive into `data/gate/run-1`.

```bash
# 2. score both models and decide
docker compose run --rm training python -m gate.check
```

The command prints the scores and every check. It ends with an error if the
gate fails. `data/reports/eval_gate.json` holds the full report, and MLflow
shows the same under the `understudy-eval-gate` experiment.

### Results from a real run

Run on 2026-12-29 on version 1 of the model. The answers were made on a free
Colab T4 in 67 seconds for 138 issues. The numbers are copied from
`data/reports/eval_gate.json`. Both models are scored against the hand labels
of the same 138 issues.

**The gate failed. Version 1 stays a candidate.**

| Field and score | Small model | Big model | Always the most common answer | Difference | 95% range of the difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| type, accuracy | 84.8% | 87.7% | 39.9% | -2.9 | -8.0 to +2.2 |
| priority, balanced accuracy | 79.8% | 87.1% | 33.3% | -7.3 | -22.4 to +2.7 |
| component, accuracy | 71.7% | 68.1% | 24.6% | +3.6 | -3.6 to +10.9 |

| Check | Result |
| --- | --- |
| Valid answers (100.0%) | passed |
| type close to the big model | passed |
| type beats the baseline | passed |
| priority close to the big model | **failed**, 7.3 points below, 5 allowed |
| priority beats the baseline | passed |
| component close to the big model | passed |
| component beats the baseline | passed |

All three fields were right at once for 53.6% of the issues with the small
model and for 50.0% with the big model.

Why priority failed, counted from the two models' answers. The answer key has
10 high, 6 low and 122 medium issues.

| Hand label | Issues | Small model right | Big model right |
| --- | ---: | ---: | ---: |
| high | 10 | 9 | 10 |
| low | 6 | 4 | 5 |
| medium | 122 | 101 | 95 |

The gap comes from two issues, one high and one low. In balanced accuracy one
low issue is worth 5.6 points, more than the whole margin. The 95% range says
the same thing: from 22 points worse to 3 points better. On plain accuracy the
small model is ahead on priority, 82.6% against 79.7%, and both are below the
88.4% of always answering medium, which is why plain accuracy is not the
score for this field.

The rule was not changed after this result. The check is too noisy with 16
rare priority issues, and the fix for that is a larger answer key, not a
wider margin.

### Design choices and the reason for each

**Both models are scored against the person, not against each other.** The
small model learned from the big one. Agreement between them would also
reward copying the big model's mistakes.

**The same issues for both models.** The export writes one file with both
labels, so no model is judged on an easier set than the other.

**A margin instead of "at least as good".** The small model exists to be
cheaper, not better. Five points is the quality the project is willing to
give up for the lower cost, and it is one number in `gate/config.py`.

**The check is per field.** One overall number could hide a field that got
much worse behind two that are fine.

**Balanced accuracy for priority.** 88% of the hand labels are medium, so
accuracy rewards a model that always says medium. With balanced accuracy
that model scores 33%, the same as guessing.

**A baseline check.** Being close to the big model is not enough if the big
model is weak on a field. The small model also has to beat the laziest
possible answer.

**A 95% range next to every difference.** With about 140 issues, a few
answers move a score by several points. The report gives the range of the
difference between the two models from 2,000 resamples of the issues, so a
reader sees how sure the result is. The decision itself uses the plain
difference, which is easier to explain and to repeat.

**The rule came before the scores.** Picking the margin after seeing the
result would make any model pass.

**The gate judges the `candidate` alias.** There is no model name to type, so
the wrong version cannot be promoted by a typo.

**Promotion is one alias.** Serving loads `champion`. Moving the alias is the
whole release, and moving it back is the rollback.

**A failed gate ends with an error.** A script, an Airflow task or a CI job
that calls it stops there without extra code.

**Predictions carry the hash of the holdout file.** The gate refuses answers
that were made for another version of the file.

**The model is loaded as in training.** The prediction script imports the
training script, so the 4 bit loading and the prompt cannot drift apart.

## Layout

```
dags/issues_pipeline.py   the Airflow DAG
pipeline/                 one module per step, plus config and the Spark session
labeling/                 prompt, batch labeling, hand check page, scoring
training/                 training files, the Kaggle job, MLflow registration
gate/                     holdout export, prediction on Colab, the eval gate
eval/                     the hand checked answer key
tests/                    pytest tests for each step
docker/Dockerfile         Airflow image with Java and the pipeline virtualenv
docker/labeling.Dockerfile   image for labeling and the hand check page
docker/training.Dockerfile   image for MLflow and the Kaggle client
docker-compose.yml        Airflow, Postgres, the labeling tools and MLflow
```
