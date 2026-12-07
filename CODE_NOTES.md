# Code notes

Things that look wrong or risky. I found them while adding comments and **did not change the code**
for any of them. Line numbers refer to the files on the `code-comments` branch (after the comments
were added). They are ordered from most to least important.

| File | Line | What looks wrong |
|---|---|---|
| src/evaluation/import_gold.py | 56-57 | **FIXED (the only code change on this branch).** It used to add only `src/evaluation` to `sys.path`, but `ticket_rules.py` is in `src/generation`, so the import failed with `ModuleNotFoundError`. It now adds `src/generation`. The usage line (line 3) also said `src/generation/import_gold.py` and now says `src/evaluation/`. |
| requirements.txt | - | `import_gold.py` needs `openpyxl`, which is not listed in requirements.txt and is not installed in the current Python. `apply_review.py --review-xlsx` needs `pandas` (and openpyxl) as well. |
| src/agent/run_agent.py | 108 | `--no-guardrails` sets only `pii_redaction` and `injection_screen` to False. `sensitive_screen` is not in that dict, so `agent.py` falls back to `True` and the sensitive-topic screen **stays on** during the "no guardrails" ablation. |
| src/common/llm.py | 242 | The cache key covers role, provider, model, temperature, max_tokens and the prompts. It does not cover `base_url` or `extra_body`. If you change those in models.yaml (for example to turn "thinking" on or off, or to point at a different local server with the same model name), you get the old cached answers back without any warning. |
| src/agent/agent.py | 169 | `_cache_usage` builds the cache key again by hand. If the key in `src/common/llm.py:242` ever changes, token and latency numbers quietly become `None` instead of raising an error. |
| src/agent/evaluate_agent.py | 249 | `--tune` saves only `c2_confidence` and `c3_confidence`. `c4_confidence` is never tuned and stays 0 (the `conditions.py` default). This may be on purpose, since c4 is described as "checks only veto", but the thesis text should say so. |
| src/generation/apply_review.py | 222 | `T-S12-0053` becomes ask_info with `target_runbook_id` set to its old runbook. `validate_tickets.py` requires the target to be in `candidate_runbooks`, which is fixed to `RB-APP-01 RB-ACC-01 RB-PWD-01 RB-PWD-02`. If the old runbook is not one of these, final_v2 fails validation for that ticket. I could not check this because it depends on the data. |
| src/generation/generate_tickets.py | 461, 506 | The dev/test split is drawn from `split_rng` only for tickets that were written successfully. If one ticket is skipped (LLM error), every later ticket in that batch can land in a different split than on a clean run. `build_dataset.py --resplit` hides this, but a batch used without re-splitting is not fully reproducible. |
| src/generation/ticket_rules.py | 112 | `banned_hits` uses plain substring matching. Short entries such as `"p1"`, `"p2"` and `"p3"` also match inside other words or codes (for example "sp1", "p2p", "ap3"). This can give false ERRORs in `validate_tickets.py`. The `--scrub-banned` option in `apply_review.py` uses word boundaries, so the two do not always agree. |
| src/agent/guardrails.py | 71 | The last phone pattern turns any run of 7-12 digits into `[PHONE_n]`, so order numbers, asset tags and ticket numbers are also hidden from the model. This is safe for privacy, but it may remove details the agent needs. |
| src/agent/run_agent.py | 134 | `except RuntimeError` is meant for the daily-budget stop, but it also catches any other `RuntimeError` (for example "Set a model for role ..." or "this index has no dense vectors") and reports it as `STOPPED`, which can look like a budget stop. |
| src/retrieval/add_aliases.py | 144 | Runbooks are written back with `yaml.safe_dump`. Any YAML comments and the original formatting in the runbook files are lost the first time the script runs. The backup folder is made only on the first add, so later runs do not back up again. |
| src/generation/audit_fit.py | 135 | `pred == "none" or conf == "low" and pred != "unclear"` depends on `and` binding before `or`. It probably does what was meant, but brackets would make the intent clear. |
| src/agent/agent.py | 309 | The evidence check (call 2) uses the same `"agent"` model role as call 1, so the model checks its own draft. This may be a deliberate design choice, but it is worth stating in the thesis. |
| src/common/llm.py | 252 | `_count_call` adds to the daily counter *before* the API call. Calls that then fail (after all retries) still count against the daily limit. |
| src/common/llm.py | 307 | `check(...)` runs whether or not `--check` is given. This is harmless, because the check makes no API calls. |
| src/agent/tools.py | 77 | `execute()` does not check the allow-list itself; it relies on the caller running `check()` first. Today nothing in `src/` calls `execute()`, so this is only a risk for future code. |
| src/evaluation/import_gold.py | 223 | Every gold ticket is stored with `blocking=True`, so its priority is computed as if it blocks work. If the workbook has a blocking column, it is ignored. |
| src/agent/evaluate_agent.py | 299 | The threshold sweep is `0, 10, ..., 100` followed by `95`, so 95 is printed after 100. This is only cosmetic. |
| src/generation/validate_tickets.py | 216 | `if not x["body"] and not x["subject"]: pass` does nothing (dead code). |
| src/generation/validate_tickets.py | 233 | The near-duplicate check compares every pair of tickets (n² / 2 pairs). It is fine for a few hundred tickets but slow for many thousands. |
| src/generation/generate_tickets.py | 42 | `hashlib` is imported but never used. |
| src/generation/make_review_sheet.py | 150 | `seen = set()` is never used. |
| src/evaluation/import_gold.py | 66 | `STYLE_KEY` is defined but never used; `style_from_hint` does the work. |
| src/generation/audit_fit.py | 186 | For out-of-policy / needs_approval tickets, `verdict` always returns ok. Only a failed judge call makes them fail, so these tickets are not really audited (the code says this is deliberate). |
| src/generation/check_label_conflicts.py | 212-230 | **FIXED (5 Dec 2026).** It used to write `<base>_conflicts.jsonl` and `<base>_conflicts_review.csv` for every run, so running test alone replaced the dev rows. It now writes one pair of files per split (`_conflicts_dev.jsonl`, `_conflicts_test.jsonl` and the matching `_conflicts_review_<split>.csv`). The old unsplit names are left over from the earlier version and are no longer written. |
| .gitattributes (missing) | - | Git on Windows (`core.autocrlf=true`) rewrites line endings of data files when a branch is switched or merged. This changed the SHA-256 of `final_v3_input.jsonl` and `final_v3_labels.jsonl` after the 4 Dec merge (content identical, bytes different). Check the hashes with `Get-FileHash` before the final runs. |
| src/agent/sensitivity_dev.py | 21-26 | The label-wrong and arguable ticket ids are typed into the file. They come from a review made after reading dev errors, so the result is post-hoc. For test, the list has to be fixed before the test run. |
| src/agent/sensitivity_dev.py, report_facts_dev.py | - | Both use paths relative to the current folder (`experiments/...`, `data/...`), so they work only from the project root. `show_errors.py` and `show_detail.py` find the root themselves. |
| src/agent/sensitivity_test.py | - | Uses relative paths, so run it from the project root. The exclusion ids live in `configs/label_exclusions_test.json` and must not be edited after the test run. The test run file name `final_v4_test_v0.jsonl` is assumed. |
| src/common/sample.py | 7-10 | A scratch file that builds an API client when it is imported. It needs `SARVAM_API_KEY` and is not used by the project. |

## Environment note (not a code issue)

The Python on this machine prints "Numpy built with MINGW-W64 on Windows 64 bits is experimental".
A one-line numpy test **crashed with a segmentation fault**. Because of that, I could not run
`retriever.py` or other numpy-based scripts to capture real example output. The example outputs in
those docstrings were written from reading the code, so the numbers in them are illustrations, not
captured output. A standard CPython build with numpy from pip should fix the crash.
