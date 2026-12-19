# IT-support ticket triage agent (M.Tech major project, IIT Patna)

An agent that reads an IT-support ticket and decides one of three actions: **resolve** (follow an approved runbook),
**ask_info** (ask one clarifying question) or **escalate** (hand it to a person). It searches 40 runbooks, drafts the fix,
checks the draft against the runbook text (the evidence check), and applies policy rules and a confidence gate.
All tools are simulated. All tickets are synthetic or hand-written. No real company data is used.

Author: Juneaidh Mohammad Shaik (PA2503MTH158). Guide: Anjali Uppu. Restart note: `PROJECT_STATE.md`.

## Status: what is frozen
- Benchmark `final_v4`: 900 synthetic tickets (350 dev, 550 test). Gold set `gold_v1`: 100 hand-written tickets.
- Test and gold were each run **once** with `--final`. Do **not** run `run_agent.py` on test or gold again with the same model.
- Thresholds were tuned on dev only and saved in `experiments/agent_thresholds.json` (c2 = 75, c3 = 95). Do not overwrite this file.
- Scoring the stored runs again costs nothing (no API calls) and gives the same numbers.

## 1. Setup (Windows PowerShell, from the project root)
Python 3.13 was used.
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Create a `.env` file in the project root (it is git-ignored; never commit it, never paste its content anywhere):
```
GEMINI_API_KEY=...      # agent model (gemini-3.5-flash-lite)
GROQ_API_KEY=...        # ticket generation and the fit judge (only needed to regenerate data)
```
Check the model setup (no API calls, the key values are not printed):
```
python src/common/llm.py --check
```
Retrieval needs the search index in `data/index`. If that folder is missing or you changed a runbook, rebuild it
(the first run downloads the small embedding model BAAI/bge-small-en-v1.5, about 67 MB, so it needs internet):
```
python src/retrieval/build_index.py --embedder fastembed
```
Always start scripts from the project root. Several scripts use paths relative to it.

## 2. How the pipeline fits together
| Stage | What happens | Main files | Output |
|---|---|---|---|
| 1. Runbooks | 40 YAML files, 12 categories, 35 auto-resolvable and 5 always sent to a person | `data/runbooks/`, `src/generation/build_runbooks.py` | the knowledge base |
| 2. Tickets | A plan decides the label; an LLM writes only the text; checks, audit and manual review follow | `src/generation/` | `data/tickets/synthetic/final_v4_*.jsonl` (frozen) |
| 3. Gold set | 100 tickets written by hand | `src/evaluation/import_gold.py` | `data/tickets/gold/gold_v1_*.jsonl` (frozen) |
| 4. Retrieval | 3 chunks per runbook; BM25 + dense search merged (hybrid), top 3 runbooks | `src/retrieval/` | `data/index/` |
| 5. Agent run | per ticket: redact personal data, screen, retrieve, **call 1** (decision and draft), **call 2** (evidence check) | `src/agent/agent.py`, `run_agent.py` | `experiments/agent_runs/<set>_<split>_<tag>.jsonl` |
| 6. Conditions | the stored outputs are turned into final actions in five ways (c1 to c5) | `src/agent/conditions.py`, `evaluate_agent.py` | `experiments/agent_eval_*.json` |
| 7. Extra checks | label-review sensitivity, evidence removal, external tickets, paired tests, error listing | see section 5 | `experiments/*` |
| 8. Demo | Streamlit app with live tickets, replay, results, human review | `src/app/` | a web page on your computer |

The conditions: **c1** standard RAG (always acts) | **c2** acts if the model's confidence reaches a threshold | **c3** acts only if
the evidence check, policy rules and a confidence threshold all pass | **c4** the full system: the model proposes, the checks can only veto a
resolve | **c5** the model's own decision, no checks. The agent runs once per ticket; the conditions are applied afterwards to the stored
records, so changing a threshold costs no new model calls.

Details of every file: `CODE_GUIDE.md` (what each file does), `CODE_NOTES.md` (known risks), `FILE_GUIDE.txt` (every file and folder).

## 3. Reproduce the report numbers (no API calls)
Dev, test and gold are scored from the stored runs. `--final` is only the safety switch for scoring test and gold; it does not run the model.
```
python src/agent/evaluate_agent.py --base data/tickets/synthetic/final_v4 --split dev
python src/agent/evaluate_agent.py --base data/tickets/synthetic/final_v4 --split test --final
python src/agent/evaluate_agent.py --base data/tickets/gold/gold_v1 --split gold --final
python src/agent/sensitivity_dev.py
python src/agent/sensitivity_test.py
python src/agent/evidence_removal.py report
```
Check that the frozen data files were not changed (compare the first 16 characters, case does not matter):
```
Get-FileHash -Algorithm SHA256 data\tickets\synthetic\final_v4_input.jsonl      # 6fc2c5bdbdfdf653
Get-FileHash -Algorithm SHA256 data\tickets\synthetic\final_v4_labels.jsonl     # 3a49d367aa3986d0
Get-FileHash -Algorithm SHA256 data\tickets\gold\gold_v1_input.jsonl            # 303c0a0faa7d28b7
Get-FileHash -Algorithm SHA256 data\tickets\gold\gold_v1_labels.jsonl           # 6d2e6dbc631091c4
```

## 4. Run the agent yourself (dev only)
```
python src/agent/run_agent.py --base data/tickets/synthetic/final_v4 --split dev --limit 5 --tag smoke   # about 10 calls
python src/agent/run_agent.py --base data/tickets/synthetic/final_v4 --split dev --tag mytry             # up to 700 calls
python src/agent/evaluate_agent.py --base data/tickets/synthetic/final_v4 --split dev --tag mytry
```
- Use a new `--tag` each time. `run_agent.py` rewrites its output file, and the default tag `v0` holds the reported run.
- Every model call is cached in `experiments/llm_cache/`. If a run stops (daily limit, network, rate limit), run the same command again; finished calls cost nothing.
- Daily limit and call spacing are set per role in `configs/models.yaml` (`max_requests_per_day`, `min_interval_s`). The daily counter is kept per role and per day in `experiments/usage_<date>.json`.
- Test and gold need `--final`. Use it only once per model, after everything is tuned on dev.

## 5. Extra checks (all read-only unless stated)
| Command | What it does |
|---|---|
| `python src/agent/paired_tests.py --base data/tickets/synthetic/final_v4 --split test` | Paired significance tests between conditions (exact McNemar test and paired bootstrap). Writes `experiments/paired_tests_*.txt/.json`. Options: `--pairs all`, `--drop-label-wrong`. |
| `python src/agent/list_bad_resolves.py --base data/tickets/synthetic/final_v4 --split test --scenario confusable` | Lists the tickets where c4 resolved wrongly, with ticket text, label, model choice and blank columns for your own verdict. Writes a CSV and a readable text file. |
| `python src/agent/evidence_removal.py run` then `report` | Dev only. Hides the right runbook and checks whether the conditions still resolve (needs API calls, about 340). |
| `python src/evaluation/external_check.py ...` | Exploratory run on 100 public tickets (see `CODE_GUIDE.md`). |
| `python src/agent/show_errors.py`, `show_detail.py` | Dev error analysis for c4. |

## 6. Try another agent model (step by step)
Goal: run the same pipeline with a different model and compare it with gemini-3.5-flash-lite, without touching the frozen results.
Nothing else changes: same tickets, same runbooks, same retrieval, same prompts and the same conditions.

1. **Back up the frozen thresholds** and keep their hash:
   ```
   Copy-Item experiments\agent_thresholds.json experiments\agent_thresholds_gemini_frozen.json
   Get-FileHash -Algorithm SHA256 experiments\agent_thresholds.json
   ```
2. **Make a separate model file.** Copy `configs\models.yaml` to `configs\models_other.yaml` (any name) and edit only the `agent:` block:
   `provider`, `model` (exact id from the provider console), `temperature: 0.0`, `api_key_env`, `base_url`, `extra_body`, `min_interval_s`, `max_requests_per_day`.
   - Set `max_tokens` generous (1500 or more): reasoning tokens of some models count toward it.
   - The model must differ from the ticket generator (Qwen) to avoid favouring its own text. The judge (gpt-oss-120b) only audited the tickets; if the new agent is a gpt-oss model, say so in the report.
   - The same model answers both calls (decision and evidence check), as in the reported runs.
3. **Check the setup:** `python src/common/llm.py --check --models configs\models_other.yaml`
4. **Smoke test (about 10 calls) and read the file:**
   ```
   python src/agent/run_agent.py --base data/tickets/synthetic/final_v4 --split dev --limit 5 --tag other_smoke --models configs\models_other.yaml
   ```
   Look at `experiments\agent_runs\final_v4_dev_other_smoke.jsonl`: is the JSON usable, are decisions sensible, are tokens recorded?
5. **Full dev run (up to 700 calls, two per ticket; split over days if the daily limit is lower):**
   ```
   python src/agent/run_agent.py --base data/tickets/synthetic/final_v4 --split dev --tag other --models configs\models_other.yaml
   ```
   At the end it prints "unusable agent outputs" and "failed evidence checks". Write both numbers down; a high count means the model does not follow the JSON format.
6. **Tune the new model's thresholds on dev into its own file.** This is the step where a mistake overwrites the frozen thresholds, so always pass `--thresholds`:
   ```
   python src/agent/evaluate_agent.py --base data/tickets/synthetic/final_v4 --split dev --tag other --tune --thresholds experiments\agent_thresholds_other.json
   ```
   Later scoring of this model must also pass `--thresholds experiments\agent_thresholds_other.json`. Without it the script silently loads the frozen Gemini thresholds.
7. **Compare on dev** with the numbers of the reported run (`experiments\agent_eval_final_v4_dev_v0.json` and the new `agent_eval_final_v4_dev_other.json`): coverage, error among handled, unsafe rate, strict accuracy, tokens and seconds per ticket.
8. **Verify the frozen file is untouched:** `Get-FileHash` of `experiments\agent_thresholds.json` must equal the hash from step 1.
9. **Test and gold (optional, only after dev is final).** This is the first run of the new model on these sets, not a rerun of Gemini, and its thresholds come from dev only:
   ```
   python src/agent/run_agent.py --base data/tickets/synthetic/final_v4 --split test --final --tag other --models configs\models_other.yaml
   python src/agent/evaluate_agent.py --base data/tickets/synthetic/final_v4 --split test --final --tag other --thresholds experiments\agent_thresholds_other.json
   ```
   The same two commands work for gold (`--base data/tickets/gold/gold_v1 --split gold`). In the report call this a secondary comparison:
   the test and gold results of the first model were seen before this run, so it is not a clean preregistered test. A clean claim about an improvement needs a new, unseen test set.
10. **Record for the report:** the exact model id, provider, date of the run, `reasoning_effort` or similar setting, thresholds, unusable-output counts, tokens and seconds per ticket.

Pitfalls:
- The cache key covers role, provider, model, temperature, `max_tokens` and the prompts, but **not** `base_url` or `extra_body`. If you change only those, you get the old cached answers back. Change the model string or temperature, or delete the cache files for that run, to force fresh calls (see `CODE_NOTES.md`).
- The usage counter is shared per role ("agent") and per day, so calls made earlier the same day with another model count toward the limit.
- The demo app uses `configs/models.yaml` and the `v0` runs. To show another model's run in the replay tab, change `SPLITS` in `src/app/app.py`.

## 7. Demo app
```
streamlit run src/app/app.py
```
Start it from the project root with the virtual environment active. The live tab needs the API key and `data/index`.
- **Try a ticket (live):** type a ticket or pick an example. Each round makes 2 model calls (10 to 20 seconds). Shows redaction counts, flags, retrieval, the proposal, the evidence check and the final action under c1 to c5.
- **Multi-turn:** if the full system (c4) asks a clarifying question, a reply box appears. Your reply is added to the ticket text and the agent runs again. The agent may ask at most 2 questions; after that a person takes over. The "Ambiguous: laptop slow" example has a sample reply.
- **Human in the loop:** tool calls that need approval (`request_access_approval`, `push_software_install`, `create_hardware_request`) wait for an Approve or Reject click; a rejected tool sends the ticket to a person. Escalated tickets go to the **Human review (demo)** tab, where a person records a decision and a note. After the outcome you can give feedback (right or wrong, and what should have happened).
- **Audit log:** every round, approval, queue entry, review and feedback is appended to `experiments/demo_audit_log.jsonl` (redacted ticket text only; the file is git-ignored). The review tab shows the last 50 events.
- **Replay stored tickets** and **Saved results** need no API calls.
- The multi-turn and approval steps are a demonstration. The evaluation in the report scores one round per ticket and does not use them.
- Do not type confidential data. Do not share a demo built from a repo that contains the gold labels (the replay tab lists the gold split when its files exist).

Tests for the demo helpers: `python tests/test_hitl.py`

## 8. Rules followed in this project
- Split by ticket, never by row. Test and gold tickets are never indexed or used for tuning.
- Labels come from the generation plan, never from the LLM. The agent reads only `*_input.jsonl`; answer keys are in `*_labels.jsonl` and are used by the evaluator only.
- Thresholds, prompts and retrieval settings are chosen on dev only. Test and gold are run once per model.
- Priority comes from a rule table (`src/generation/ticket_rules.py`), never from words in the ticket.
- The agent model differs from the ticket generator and from the judge.
- All numbers in the report come from runs on this machine.

## 9. Known limits (see the report for the full list)
Synthetic benchmark; one agent model and one run per set; runbooks drafted with an LLM and checked against public documents but not reviewed by a support engineer;
simulated tools; rule-based redaction. This repository is public and contains the gold labels.

## 10. Layout
```
data/runbooks/   40 runbooks (YAML)           data/taxonomy/   categories and simulated tool names
data/tickets/    synthetic/, gold/, external/ data/index/      search index (rebuildable)
configs/         agent.yaml, models.yaml      experiments/     runs, evaluations, cache, logs
src/             common, generation, retrieval, agent, evaluation, app, guardrails, tools
tests/           test_hitl.py                 reports/         thesis text and figures
archive/         files not needed to run or reproduce the report (old versions, one-off scripts); nothing deleted
```

## 11. Rebuilding the data (not needed for the report)
`final_v4` and `gold_v1` are frozen; do not regenerate them. The steps are listed so the method can be repeated on a new benchmark. Details and the
exact options of each script are in `CODE_GUIDE.md`.
1. Set a model per role in `configs/models.yaml` and check it: `python src/common/llm.py --check`
2. Dry run (no cost) and pilot: `python src/generation/generate_tickets.py --n 40 --seed 1 --dry-run`, then `--n 20 --seed 1`
3. Validate each batch: `python src/generation/validate_tickets.py data/tickets/synthetic/tickets_seed1_n20`
4. Audit the fit of each ticket to its label: `python src/generation/audit_fit.py data/tickets/synthetic/tickets_seed1_n20 --role generation`
5. Merge, remove near-duplicates and split: `python src/generation/build_dataset.py <batch bases> --out <name> --resplit` (the v4 merge used `merge_v4.py`)
6. Read the rejected tickets, review a sample by hand, and apply the review with `apply_review.py`.
7. Labels come from the plan, never from the LLM. The agent loads only `*_input.jsonl`.

Runbook verification: each runbook has a `verification` block (status, sources checked, notes). Statuses: checked_official_docs, checked_vendor_docs,
checked_community_answers, checked_generic_guides_only, not_verifiable_company_specific, unverified.
