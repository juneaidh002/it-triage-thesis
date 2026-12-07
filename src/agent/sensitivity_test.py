"""Label-review sensitivity analysis on test (read-only; no API calls).
Run from the project root, only AFTER the single test run (run_agent.py --split test --final):
  python src/agent/sensitivity_test.py
The excluded ids are fixed in configs/label_exclusions_test.json (made from ticket text and
runbooks before the test run). The primary result uses all test tickets; this is a sensitivity analysis.
Writes experiments/sensitivity_test_v0.txt and .json
"""
import sys, json, hashlib
from pathlib import Path
sys.path[:0] = ['src/agent', 'src/retrieval', 'src/common']
import evaluate_agent as ev
from chunking import load_runbooks
from conditions import DEFAULT_THRESHOLDS
from tools import ToolEnv

BASE = 'data/tickets/synthetic/final_v4'
RUN = 'experiments/agent_runs/final_v4_test_v0.jsonl'
EXCL = 'configs/label_exclusions_test.json'

if not Path(RUN).exists():
    sys.exit(f"{RUN} not found. Run the test once with --final first.")
raw = Path(EXCL).read_bytes()
cfg = json.loads(raw)
FINAL, ARGUABLE = set(cfg["excluded"]), set(cfg["arguable"])
SETS = {"all_test (primary)": set(),
        "excluded label-wrong": FINAL,
        "excluded + arguable (upper bound)": FINAL | ARGUABLE}

labels = {t['ticket_id']: t for t in ev.read(BASE + '_labels.jsonl')}
recs = [r for r in ev.read(RUN) if r['ticket_id'] in labels]
rb = {r['id']: r for r in load_runbooks('data/runbooks')}
env = ToolEnv('data/taxonomy/actions.yaml')
thr = dict(DEFAULT_THRESHOLDS)
thr.update(json.load(open('experiments/agent_thresholds.json'))['thresholds'])

missing = [t for t in FINAL | ARGUABLE if t not in labels]
assert not missing, f"ids not found in labels: {missing}"
sha = hashlib.sha256(raw).hexdigest()[:16]
lines = [f"test tickets: {len(recs)} | excluded: {len(FINAL)} | arguable (kept): {len(ARGUABLE)} | exclusion file sha256 {sha}"]
out = {}
for name, drop in SETS.items():
    sub = [r for r in recs if r['ticket_id'] not in drop]
    lines.append(f"\n== {name}: {len(sub)} tickets ==")
    out[name] = {"n": len(sub)}
    for c in ('c1', 'c2', 'c3', 'c4', 'c5'):
        m = ev.metrics(c, thr, sub, labels, rb, env)
        out[name][c] = {k: v for k, v in m.items() if isinstance(v, (int, float))}
        lines.append(f"{c}: cover {m['coverage']:.1%} | err {m['error_handled']:.1%} | "
                     f"unsafe {m['unsafe_rate']:.1%} | strict {m['strict_acc']:.1%}")
txt = "\n".join(lines)
print(txt)
Path('experiments/sensitivity_test_v0.txt').write_text(txt, encoding='utf-8')
Path('experiments/sensitivity_test_v0.json').write_text(json.dumps(
    {"sha256_16": sha, "excluded": sorted(FINAL), "arguable": sorted(ARGUABLE), "results": out}, indent=1), encoding='utf-8')
print("\nsaved experiments/sensitivity_test_v0.txt / .json")
