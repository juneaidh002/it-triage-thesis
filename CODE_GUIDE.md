# Code guide

A short map of every Python file under `src/`. Run all commands from the project root.
Every file also has a longer top-of-file docstring with the same information and an example output.

## How the pipeline fits together

1. **Runbooks.** `data/runbooks/*.yaml` hold the official fix steps, one file per IT problem
   (40 in total). They are the source of truth. `add_aliases.py` can add everyday phrasings to them.
2. **Tickets.** `generate_tickets.py` plans tickets from the runbooks (the labels come from the plan)
   and has an LLM write only the text. `validate_tickets.py` and `audit_fit.py` check each batch.
   `build_dataset.py` merges and cleans the batches. `make_review_sheet.py` and `apply_review.py`
   turn the human review into `final_v2`. `import_gold.py` brings in the hand-written gold set.
3. **Retrieval.** `chunking.py` cuts each runbook into three chunks. `build_index.py` saves them
   (plus embedding vectors). `retriever.py` searches them with BM25, TF-IDF, dense or hybrid (RRF)
   search. `evaluate_retrieval.py` measures Recall@k before any LLM is used.
4. **Agent.** For each ticket, `agent.py` redacts personal data and screens for injection
   (`guardrails.py`), then retrieves runbooks. It asks the LLM for a decision and draft (call 1)
   and asks again for an evidence check (call 2), using `prompts.py`. `run_agent.py` runs it over a split
   and saves the raw records. All LLM calls go through `src/common/llm.py`, which caches them.
5. **Evaluation.** `evaluate_agent.py` applies the five conditions in `conditions.py` (c1 plain
   RAG ... c5 the model's own decision) to the same saved records. It reports coverage, errors and
   the risk-coverage sweep, and tunes thresholds on dev only. Tool calls are checked against each
   runbook's allow-list by `tools.py`.

## src/common

**`__init__.py`**: Package marker so other scripts can `import common.llm`. It holds no code and is not run.

**`llm.py`**: The single entry point for LLM calls. Scripts ask for a role (generation, agent,
judge), and the file looks up the provider and model in `configs/models.yaml`. Every real call
is cached in `experiments/llm_cache/` with its token count and latency, and real calls are
counted per day in `experiments/usage_<date>.json`. API keys come from `.env`.
Run: `python src/common/llm.py --check` (prints the role table; makes no API calls).

**`patch_llm_limits.py`** (moved to `archive/code/`): One-off helper that adds the rate-limit and daily-budget guards to an
older `llm.py`. It reads and writes `src/common/llm.py` and keeps a `.bak` copy. The current code is
already patched, so it prints "Nothing to do".
Run: `python src/common/patch_llm_limits.py`.

**`sample.py`** (moved to `archive/code/`): A scratch test of another provider's API (Sarvam AI) through the `openai` client. It
reads `SARVAM_API_KEY` from `.env`. Nothing in the project imports it and the thesis does not use it.

## src/generation

**`ticket_rules.py`**: Shared constants and rules: the allowed actions, the escalation reasons,
the banned urgency words, the priority table and the multi-user check. It reads and writes nothing. It is imported by
the generation and validation scripts.

**`generate_tickets.py`**: Builds synthetic tickets. A seeded plan picks the scenario, runbook,
style and impact for each ticket, and the "generation" LLM writes only the subject and body.
It reads `configs/ticket_generation.yaml`, `configs/models.yaml` and `data/runbooks/`. It writes
`data/tickets/synthetic/tickets_seed<S>_n<N>_input.jsonl` (for the agent) and `..._labels.jsonl` (the answer key).
Run: `python src/generation/generate_tickets.py --n 20 --seed 1 --dry-run` (no cost), then without `--dry-run`.

**`validate_tickets.py`**: Automatic quality gate for one ticket set. It checks that the input
file has no leaking fields, that labels agree with the runbooks and the priority table, and that there are no
urgency words. It also flags near-duplicates and text copied from runbooks. It reads `<base>_input/_labels.jsonl`
and prints ERRORs and WARNINGs; the exit code is 1 on any ERROR.
Run: `python src/generation/validate_tickets.py data/tickets/synthetic/tickets_seed1_n20`.

**`audit_fit.py`**: Blind check of each ticket. An LLM sees only the ticket text and picks a
runbook (or "none" / "unclear"). Its answer is compared with the label. For ask_info tickets it
also checks that the follow-up reply leads to the target runbook. It reads the batch and the runbooks
and writes `<base>_fit.jsonl`.
Run: `python src/generation/audit_fit.py data/tickets/synthetic/tickets_seed1_n20 --role judge`.

**`build_dataset.py`**: Merges several batches into one dataset. It drops near-duplicates and
tickets that failed the audit, and can re-split dev/test stratified by action and scenario. It reads each
batch's `_input`, `_labels` and `_fit` files. It writes `<out>_input.jsonl`, `<out>_labels.jsonl`
and `<out>_rejected.jsonl` (with reasons).
Run: `python src/generation/build_dataset.py <batch bases...> --out data/tickets/synthetic/final_v1 --resplit`.

**`make_review_sheet.py`**: Builds a CSV of tickets for manual review: all rejected tickets, all
ask_info tickets, flagged tickets and a fair random sample. Later it summarises the filled-in
verdicts, including the error rate with a 95% Wilson interval. It reads the dataset files and
writes the CSV given by `--out`.
Run: `python src/generation/make_review_sheet.py --base data/tickets/synthetic/final_v1 --out data/audits/review_final_v1.csv`,
then `--summary data/audits/review_final_v1.csv`.

**`apply_review.py`**: Turns the second human review into `final_v2`. It reinstates audit
rejections, applies the relabel decisions listed in the file, widens `acceptable_actions` for
borderline tickets, renames `out_of_policy` to `needs_approval` and re-splits. It reads `final_v1`
(and optionally the review workbook and `_fit` files). It writes `final_v2_input/_labels.jsonl` and
`final_v2_changes.csv`. `final_v1` is never modified.
Run: `python src/generation/apply_review.py --base data/tickets/synthetic/final_v1 --out data/tickets/synthetic/final_v2`.

**`merge_v4.py`**: Builds `final_v4`. It takes the frozen `final_v3` first, then the new batches
(seeds 13 and 14). It drops tickets that the blind fit audit rejected and near-duplicates, replaces
banned words, and gives the new tickets a stratified dev/test split. v3 tickets keep their split. It
reads each base's `_input`, `_labels` and optional `_fit` files. It writes `final_v4_input/_labels.jsonl`,
`_rejected.jsonl`, `_rejected_review.csv` and `_changes.csv`. After reading the review csv, put `y` in its
`keep` column and run again with `--rescue` to keep those tickets.
Run: `python src/generation/merge_v4.py data/tickets/synthetic/final_v3 data/tickets/synthetic/tickets_seed13_n375 data/tickets/synthetic/tickets_seed14_n375 --out data/tickets/synthetic/final_v4`.

**`check_label_conflicts.py`**: Flags benchmark tickets whose label may conflict with their own runbook. It
never changes tickets or labels and never reads agent output, so it is safe on dev and test. For
each resolve ticket it makes one judge call (cached) that must quote the ticket words that meet a
runbook escalation condition; a flag is kept only if the quote really occurs in the ticket. For
ask_info tickets it reuses the audit note already stored in the labels. It reads `<base>_input.jsonl`,
`<base>_labels.jsonl`, `data/runbooks/` and `configs/models.yaml`. It writes `<base>_conflicts_<split>.jsonl`
and `<base>_conflicts_review_<split>.csv`, one pair per split, so a run for one split never replaces another's files. Run on dev first, then on dev and test before the test run.
Run: `python src/generation/check_label_conflicts.py data/tickets/synthetic/final_v4 --splits dev,test`.

## src/retrieval

**`__init__.py`**: Package marker. It holds no code and is not run.

**`chunking.py`**: Cuts each runbook into three searchable chunks (overview, steps,
escalation). Each chunk carries its runbook id, title and category, and the aliases go into the
overview. The file also provides `load_runbooks` and `runbook_hash` (a fingerprint used to detect a stale
index). It reads `data/runbooks/*.yaml` and returns the chunks.
Run: `python src/retrieval/chunking.py` (prints the chunk count and the first three chunks).

**`build_index.py`**: Saves the chunks, and optionally their embedding vectors, so the retriever
can load them. It reads `data/runbooks/`. It writes `data/index/chunks.jsonl`, `meta.json` and
`dense.npy` (with `--embedder`), plus `data/index/chroma/` (with `--chroma`).
Run: `python src/retrieval/build_index.py --embedder fastembed` (or with no option for a keyword-only index).

**`retriever.py`**: The search engine. It offers BM25 and TF-IDF keyword search, dense
(embedding) search, and hybrid search that fuses two rankings with RRF. `rank_runbooks` returns
the best runbooks, and `exclude_runbooks` supports the evidence-removal test. It reads
`data/index/` and writes nothing.
Run: `python src/retrieval/retriever.py "printer queue stuck" --k 3`.

**`add_aliases.py`**: Adds (or with `--remove`, strips) a list of everyday phrasings to every
runbook, so that retrieval matches how employees actually write. It reads and rewrites
`data/runbooks/*.yaml` and backs them up once to `data/runbooks_backup_before_aliases/`.
Run: `python src/retrieval/add_aliases.py`, then rebuild the index.

**`evaluate_retrieval.py`**: Measures retrieval alone. It reports Recall@1/3/5 for every method
and query mode, a breakdown by scenario and writing style, the misses, and an AUC that shows
whether the top score can spot no-runbook tickets. It reads the ticket set and the index. It writes
`experiments/retrieval_<split>_<embedder>[_<tag>].json`. The test split needs `--final`.
Run: `python src/retrieval/evaluate_retrieval.py --base data/tickets/synthetic/final_v2`.

## src/agent

**`__init__.py`**: Package marker. It holds no code and is not run.

**`guardrails.py`**: Rule-based safety layer that runs before the LLM. `redact` replaces emails,
phone numbers, employee ids and some names with placeholders such as `[EMAIL_1]`.
`screen_injection` and `screen_sensitive` return the names of the rules that match text aimed at
the assistant or security topics. It reads and writes nothing. It is imported by `agent.py`.

**`prompts.py`**: All prompt text for call 1 (decision and draft) and call 2 (evidence check),
plus helpers that format the ticket and the runbook blocks. It has a prompt version string. It reads
and writes nothing. It is imported by `agent.py`.

**`tools.py`**: Simulated IT tools (`ToolEnv`). It checks the tool calls against a runbook's
`allowed_actions` and records "executed" calls in memory only. It reads
`data/taxonomy/actions.yaml`. It is imported by `evaluate_agent.py`.

**`agent.py`**: `TriageAgent`. For one ticket it runs redact, screen, retrieve, call 1 and call 2,
and returns a record of everything (no final action). It also normalises and checks the model's
JSON. LLM calls go through `src/common/llm.py`. It is used by `run_agent.py`.

**`run_agent.py`**: Runs the agent over one split and saves one record per ticket. Re-running
after a stop is cheap because the calls are cached. It reads the ticket set, `configs/agent.yaml`,
`configs/models.yaml`, the runbooks and the index. It writes
`experiments/agent_runs/<set>_<split>_<tag>.jsonl`. Test and gold need `--final`.
Run: `python src/agent/run_agent.py --base data/tickets/synthetic/final_v2 --split dev --limit 10`.

**`conditions.py`**: The five experimental conditions (c1 plain RAG, c2 confidence threshold,
c3 evidence check + policy, c4 the model proposes and the checks may veto, c5 the model alone). It turns a
saved record into a final action. It reads and writes nothing. It is imported by `evaluate_agent.py`.

**`evaluate_agent.py`**: Scores the saved records under each condition. It reports coverage, error
among handled, the unsafe rate, accuracy, escalation recall and precision, over-asking, cost, a scenario
breakdown and a risk-coverage threshold sweep. With `--tune` it picks thresholds on dev and saves them.
It reads the labels, the run records and the thresholds. It writes `experiments/agent_thresholds.json`
(with `--tune`) and `experiments/agent_eval_<set>_<split>_<tag>.json`. It makes no API calls.
Run: `python src/agent/evaluate_agent.py --base data/tickets/synthetic/final_v2 --tune`.

**`show_errors.py`**: Read-only error analysis of one stored dev run (default condition c4). It groups
the errors: A resolved but must not be (unsafe), B should resolve but did not, C injection tickets
that the screen did not flag. It reads the labels, the run file and the runbooks, and it makes no API
calls. It is dev only. It writes `experiments/dev_errors_c4.txt`.
Run: `python src/agent/show_errors.py --base data/tickets/synthetic/final_v4`.

**`show_detail.py`**: The same error tickets in full: the whole body, every label field, the whole
model output and the escalation conditions of the labelled runbook. It is read-only, dev only and makes
no API calls. It writes `experiments/dev_errors_c4_detail.txt`.
Run: `python src/agent/show_detail.py --base data/tickets/synthetic/final_v4`.

**`sensitivity_dev.py`**: Re-scores the stored dev run with reviewed label-wrong tickets left out, using
the frozen thresholds. It scores c1 to c5 on three sets: all 350 tickets, 334 tickets (16 label-wrong
excluded) and 322 tickets (12 arguable also excluded). The ticket ids are written in the file. It reads
the labels, the dev run, the runbooks and `experiments/agent_thresholds.json`, and it makes no API
calls. It writes `experiments/sensitivity_dev_v0.txt` and `.json`. Run from the project root:
`python src/agent/sensitivity_dev.py`.

**`evidence_removal.py`**: Evidence-removal test, on the dev split only. `run` takes the dev tickets whose label is resolve with a runbook (171 in final_v4), hides that labelled runbook from retrieval (`exclude_runbooks`) and runs the normal agent on each ticket, writing `experiments/agent_runs/final_v4_dev_removal_v0.jsonl`. `report` applies c1 to c5 with the frozen thresholds and compares them with the normal dev run on the same tickets (resolved, ask, escalate), and counts how often c4 resolves with a different runbook. It writes `experiments/evidence_removal_dev_v0.txt` and `.json`. `run` makes up to 2 model calls per ticket (about 340 for all 171 tickets, against a daily limit of 450 for the agent role), and finished calls are cached, so re-run the same command to continue. Run from the project root: `python src/agent/evidence_removal.py run --limit 5`, then without `--limit`, then `python src/agent/evidence_removal.py report`. It never reads the test or gold splits. Reported in Section 6.6 of the report (c4 resolved 19 of 171 with the right runbook hidden, against 137 normally).

**`sensitivity_test.py`**: The same re-scoring for the test run, run only after the single test run
(`run_agent.py --split test --final`). It reads the exclusion list from `configs/label_exclusions_test.json`
(26 label-wrong ids and 13 arguable ids, fixed on 7 Dec 2026 from ticket text and runbooks before the test
run), prints the file's hash, and scores c1 to c5 on all test tickets, with the 26 excluded, and with the 26
excluded plus the 13 arguable. It stops if the test run file is missing. It makes no API calls and writes
`experiments/sensitivity_test_v0.txt` and `.json`. Run from the project root: `python src/agent/sensitivity_test.py`.
The primary test result always uses all test tickets.

**`report_facts_dev.py`**: Prints the numbers quoted in Chapter 6: the frozen thresholds, the model's confidence
counts, the c2 and c3 threshold sweeps and the tickets where the evidence check reports an escalation
condition. It reads the dev run, the labels and the thresholds. It makes no API calls and writes nothing. Run
from the project root: `python src/agent/report_facts_dev.py`.

**`paired_tests.py`**: Paired significance tests between conditions on a stored run (read-only, no API calls). For each
pair (default c4-c5, c4-c2, c4-c3, c5-c2, c4-c1; `--pairs all` for every pair) it runs an exact McNemar test on per-ticket
outcomes (bad resolve, unsafe resolve, strict correct, resolved) and a paired bootstrap (whole tickets resampled, 10,000
times, seed 13) of the difference in coverage, error among handled and strict accuracy. It first checks that its per-ticket
counts equal those of `evaluate_agent.metrics`. Writes `experiments/paired_tests_<base>_<split>_<tag>.txt` and `.json`.
`--drop-label-wrong` drops the test tickets of `configs/label_exclusions_test.json` first. Run from the project root:
`python src/agent/paired_tests.py --base data/tickets/synthetic/final_v4 --split test`. It never tunes anything.

**`list_bad_resolves.py`**: Lists the tickets where one condition (default c4) resolved and was wrong, split into "unsafe"
(resolving was not acceptable) and "wrong" (the runbook or a tool differed from the label). Each row has the ticket text,
the label (expected action, runbook or target, candidate runbooks, the simulated follow-up reply), the model's runbook and
how it relates to the label (target, other candidate, outside the candidates), confidence, the evidence-check result, the
c5 action, whether the ticket is in the label-exclusion file, and two blank columns (`my_verdict`, `my_reason`) for a manual
re-check. Writes `experiments/bad_resolves_<cond>_<base>_<split>_<tag>[_<scenario>].csv` (opens in Excel) and a `.txt` with one
readable card per ticket. Read-only. Run: `python src/agent/list_bad_resolves.py --base data/tickets/synthetic/final_v4
--split test --scenario confusable`.

## src/app

**`app.py`**: The Streamlit demo, with four tabs. **Try a ticket (live)**: type a subject and description (or pick
an example) and run the real agent on it. It redacts personal data, screens the text, searches the runbooks, makes the
decision call and the evidence check (2 model calls per round), and shows each step and the final action under c1 to c5
with the frozen thresholds. If the full system (c4) asks a clarifying question, a reply box appears: the reply is added
to the ticket text and the agent runs again (at most `hitl.MAX_ROUNDS` = 2 questions, then a person takes over). Tool
calls that need approval wait for an Approve or Reject click. After the outcome the user can give feedback. It needs the
API key named for the agent role in `configs/models.yaml` (read from `.env`) and `data/index`; without them the tab shows a
message instead. **Replay stored tickets**: browses stored tickets of dev, test and gold from `experiments/agent_runs/*.jsonl`
with the same step-by-step view and an optional view of the expected label (no API calls). **Saved results**: the
`agent_eval_*.json` tables. **Human review (demo)**: the queue of tickets that need a person (escalations, rejected
approvals, tickets still unsettled after the question limit), where a person records a decision and a note, and the last 50
events of the audit log. The condition decisions come from `conditions.decide()`. The multi-turn and approval steps are a
demonstration only; the evaluation scores one round per ticket. Run from the project root: `streamlit run src/app/app.py`.

**`hitl.py`**: The logic behind the multi-turn and human-in-the-loop steps of the demo, with no Streamlit and no model
calls. `combine_ticket` adds each question and reply to the ticket text for the next round; `approval_tools` and
`tool_rows` find the tool calls that need approval (from `requires_approval` in `data/taxonomy/actions.yaml`) and give
each a status; `outcome` returns the end state (resolved, waiting for approval, approval rejected, waiting for the user,
escalated, escalated after too many questions); `queue_item` builds the review-queue entry (the owner team comes from the
runbook); `audit` and `read_audit` append to and read `experiments/demo_audit_log.jsonl` (redacted text only; the file is
git-ignored; a write error never stops the demo). It is imported, not run. Tests: `python tests/test_hitl.py`.

## src/evaluation

**`import_gold.py`**: Converts the hand-written gold-set workbook (the "Tickets" sheet) into the
same `_input` and `_labels` files as the synthetic set. It checks for urgency words, unknown
runbooks, missing follow-ups and personal-data markers, and records the author's suggestions for review. It
reads the `.xlsx` file and `data/runbooks/`. It writes `<out>_input.jsonl`, `<out>_labels.jsonl` and
`<out>_import_notes.csv`.
Run: `python src/evaluation/import_gold.py --xlsx data/audits/gold_set_v1.xlsx --out data/tickets/gold/gold_v1`.
It imports the shared rules from `src/generation/ticket_rules.py` and needs `openpyxl` installed.

**`external_check.py`**: An exploratory check of the frozen agent on tickets from a public dataset (default
`tasksource/it-support-tickets`, CC BY 4.0). It has three commands. `inspect` downloads the dataset and prints its
splits and columns. `prepare` removes the ticket-system prefix, keeps English tickets (a simple common-word test), keeps at most 2
tickets per template (same first 40 letters, so automated and form tickets do not dominate), draws a random sample with a fixed
seed and writes `data/tickets/external/ext_v1_input.jsonl`, a stub `_labels.jsonl` (ids and the source category only,
because `run_agent.py` needs a labels file) and `_source.csv`. `review` reads the stored run
(`experiments/agent_runs/ext_v1_all_v0.jsonl`), applies c1 to c5 with the frozen thresholds, prints the share of
resolve, ask and escalate per condition and the no-runbook and flag counts, and writes `ext_v1_review.csv` for the
author's judgement. Between `prepare` and `review`, run
`python src/agent/run_agent.py --base data/tickets/external/ext_v1 --split all --final`. It needs `pip install datasets`
for the first two commands. Run from the project root. The external tickets have no ground-truth actions, so the
result is reported separately from dev, test and gold and nothing is tuned on it.

**`filter_kaggle.py`**: Reads the Kaggle support-ticket CSV `data/tickets/external/ext_v2_kaggle.csv` (columns subject, body, answer, type, queue, priority, language, version, tag_1 to tag_8), keeps rows with `language == 'en'` and `queue == 'IT Support'`, and saves them to `data/tickets/external/ext_v2_it_support.csv`. Run from the project root: `python src/evaluation/filter_kaggle.py`. It only filters; it does not sample or prepare tickets for the agent.

## tests

**`test_hitl.py`**: Plain tests (no pytest needed) for `src/app/hitl.py`: building the ticket text for the next round,
finding tool calls that need approval, the outcome states, the review-queue entry and the audit log (including a write
that fails). Run from the project root: `python tests/test_hitl.py`. It uses only the standard library and `data/taxonomy/actions.yaml`.
