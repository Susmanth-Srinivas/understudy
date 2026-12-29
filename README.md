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
| 4 | Fine tuning and model registry | |
| 5 | Eval gate and promotion rule | |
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

## Layout

```
dags/issues_pipeline.py   the Airflow DAG
pipeline/                 one module per step, plus config and the Spark session
labeling/                 prompt, batch labeling, hand check page, scoring
eval/                     the hand checked answer key
tests/                    pytest tests for each step
docker/Dockerfile         Airflow image with Java and the pipeline virtualenv
docker/labeling.Dockerfile   image for labeling and the hand check page
docker-compose.yml        Airflow, Postgres and the labeling tools
```
