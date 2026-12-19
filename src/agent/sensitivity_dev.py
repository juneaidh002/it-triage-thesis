"""Label-review sensitivity analysis on dev (read-only; no API calls).
Run from the project root:
  python src/agent/sensitivity_dev.py
Uses the stored dev run, the frozen thresholds and the frozen v4 labels.
Writes experiments/sensitivity_dev_v0.txt and .json
"""
import sys, json
from pathlib import Path
sys.path[:0] = ['src/agent', 'src/retrieval', 'src/common']
import evaluate_agent as ev
from chunking import load_runbooks
from conditions import DEFAULT_THRESHOLDS
from tools import ToolEnv

BASE = 'data/tickets/synthetic/final_v4'
RUN = 'experiments/agent_runs/final_v4_dev_v0.jsonl'

def ids(s):
    """Turn a string of ticket numbers into a set of ticket ids (T-<number>)."""
    return {"T-" + x for x in s.split()}

# Manual label review (post-hoc, made after seeing dev errors; text-only rule)
RESOLVE_COND_STATED = ids("S11-0089 S12-0014 S12-0071 S13-0163 S13-0265 S13-0282 S14-0151 S14-0267 S14-0348")
ASK_ACTIONABLE      = ids("S12-0019 S12-0134 S14-0046 S14-0075 S14-0171 S14-0351")
ESCALATE_NO_COND    = ids("S13-0322")
FINAL = RESOLVE_COND_STATED | ASK_ACTIONABLE | ESCALATE_NO_COND
ARGUABLE = ids("S12-0040 S12-0079 S14-0080 S14-0173 S14-0356 S13-0204 S13-0315 S11-0029 "
               "S12-0022 S13-0234 S12-0041 S14-0248")
SETS = {"all_350 (primary)": set(),
        "final_label_wrong (excluded)": FINAL,
        "final + arguable (upper bound)": FINAL | ARGUABLE}

labels = {t['ticket_id']: t for t in ev.read(BASE + '_labels.jsonl')}
recs = [r for r in ev.read(RUN) if r['ticket_id'] in labels]
rb = {r['id']: r for r in load_runbooks('data/runbooks')}
env = ToolEnv('data/taxonomy/actions.yaml')
thr = dict(DEFAULT_THRESHOLDS)
thr.update(json.load(open('experiments/agent_thresholds.json'))['thresholds'])

missing = [t for t in FINAL | ARGUABLE if t not in labels]
assert not missing, f"ids not found in dev labels: {missing}"

out, lines = {}, []
lines.append(f"dev tickets: {len(recs)} | excluded final: {len(FINAL)} | arguable: {len(ARGUABLE)}")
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
Path('experiments/sensitivity_dev_v0.txt').write_text(txt, encoding='utf-8')
Path('experiments/sensitivity_dev_v0.json').write_text(json.dumps(
    {"excluded_final": sorted(FINAL), "arguable": sorted(ARGUABLE), "results": out}, indent=1), encoding='utf-8')
print("\nsaved experiments/sensitivity_dev_v0.txt / .json")
