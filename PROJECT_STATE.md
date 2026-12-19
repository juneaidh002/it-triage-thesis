# PROJECT_STATE.md

Restart note for the M.Tech major project. Written 18 Dec 2026. Read this first, then CODE_GUIDE.md, CODE_NOTES.md and FILE_GUIDE.txt.

## What the project is
- IT-support ticket triage agent: for each ticket it decides resolve, ask_info or escalate.
- It uses 40 runbooks (12 categories), hybrid retrieval, an evidence check, policy rules, a confidence gate and simulated tools.
- Agent model: gemini-3.5-flash-lite. The thesis is for the M.Tech (AI and Data Science) at IIT Patna. Student: Juneaidh Mohammad Shaik (PA2503MTH158). Guide: Anjali Uppu.
- The old topics (RUL on NASA C-MAPSS, biomedical RAG) are dropped. Ignore any old text that mentions them.

## Frozen: do not change or rerun
- Benchmark `final_v4`: 900 synthetic tickets (350 dev, 550 test). Gold set `gold_v1`: 100 hand-written tickets.
- Test and gold were each run once with `--final`. Do NOT rerun them.
- Thresholds are fixed in `experiments/agent_thresholds.json` (tuned on dev only): c2 = 75, c3 = 95.
- Frozen file hash prefixes (check with Get-FileHash, SHA-256): final_v4_input 6fc2c5bdbdfdf653; final_v4_labels 3a49d367aa3986d0; final_v3_input 41b9f0c154844504; final_v3_labels 5d7d860d08294c5e; gold_v1_input 303c0a0faa7d28b7; gold_v1_labels 6d2e6dbc631091c4.
- `configs/label_exclusions_test.json` must not be edited after the test run.

## Results (all from my own runs; test n=550)
| Condition | Coverage % | Error among handled % | Unsafe % | Strict accuracy % |
|---|---|---|---|---|
| c1 | 100 | 52.9 | 100 | 48.5 |
| c2 | 61.5 | 35.5 | 41.3 | 61.6 |
| c3 | 2.7 | 6.7 | 0.4 | 40.2 |
| c4 | 42.7 | 15.3 | 12.0 | 79.5 |
| c5 | 44.4 | 17.2 | 14.1 | 78.9 |
- Gold (n=100): c4 and c5 identical, 40 resolved, 2.5% error, strict accuracy 93.
- Evidence-removal test (dev only): c4 resolved 137 of 171 normally and 19 with the right runbook hidden.
- External check (100 public tickets, exploratory): c4 resolved 10, asked 25, escalated 65. The judgements are my own; no ground truth.

## Standing rules
- Reports follow the IIT Patna Documentation Format. Numbers must come from my own runs or repo files. Never invent results or citations.
- Tune on dev only. Split by ticket, not row. Always flag leakage and evaluation issues.
- Plain, original wording (strict plagiarism check). References numbered by first citation, superscript.
- When a code file is added, update CODE_GUIDE.md, CODE_NOTES.md and FILE_GUIDE.txt.
- Do not show secrets from `.env`. The repo is public and contains the gold labels (a conscious choice, 18 Dec 2026).

## Deliverables and status
- Final report (docx and pdf, IIT Patna format): done, 78 PDF pages (66 numbered body pages). Chapters 1-9, Appendix A (external check), References.
- Streamlit demo: `streamlit run src/app/app.py` from the project root.
- Viva: not prepared. Start only when asked.

## Still open
- Confirm in the report: reference 13 (dataset authors and title), the AI-assistance declaration, the Certificate and Declaration wording, that I checked the external review sheet by hand, and the reason c4 and c5 were added.
- Spot-check the Chapter 2 paper numbers against the papers.
- Plagiarism and AI-writing check on the final report.
- README with run instructions; rotate the Groq key (optional); .gitignore cleanup.
- Claude Docs still say "(draft)" in the Chapter 6 title and need the Appendix A wording.
