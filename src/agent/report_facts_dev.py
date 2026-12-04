"""Facts quoted in Chapter 6 (read-only, no API calls). Run from project root:
  python src/agent/report_facts_dev.py
"""
import sys, json, collections
sys.path[:0] = ['src/agent', 'src/retrieval', 'src/common']
import evaluate_agent as ev
from chunking import load_runbooks
from conditions import DEFAULT_THRESHOLDS
from tools import ToolEnv

BASE = 'data/tickets/synthetic/final_v4'
labels = {t['ticket_id']: t for t in ev.read(BASE + '_labels.jsonl')}
recs = [r for r in ev.read('experiments/agent_runs/final_v4_dev_v0.jsonl') if r['ticket_id'] in labels]
rb = {r['id']: r for r in load_runbooks('data/runbooks')}
env = ToolEnv('data/taxonomy/actions.yaml')
tj = json.load(open('experiments/agent_thresholds.json'))
thr0 = dict(DEFAULT_THRESHOLDS); thr0.update(tj['thresholds'])
print("frozen thresholds:", tj['thresholds'], "| feasible:", tj['feasible'], "| max_error:", tj['max_error'])

# 1. Model confidence over all dev tickets
conf = collections.Counter(r['agent_out']['resolution_confidence'] for r in recs)
print("\nconfidence value -> tickets:", sorted(conf.items()))
print("confidence >= 90:", sum(v for k, v in conf.items() if k >= 90), "of", len(recs))

# 2. Model decision = resolve
res = [r for r in recs if r['agent_out']['decision'] == 'resolve']
cr = [r['agent_out']['resolution_confidence'] for r in res]
print("model chose resolve:", len(res), "| confidence >= 90:", sum(c >= 90 for c in cr), "| exactly 90:", sum(c == 90 for c in cr))

# 3. Threshold sweeps for c2 and c3 (same metric code as evaluate_agent.py)
for c, key, taus in (("c2", "c2_confidence", (70, 75, 80, 85, 90, 95)), ("c3", "c3_confidence", (0, 75, 90, 95))):
    print(f"\n{c} sweep (threshold: resolved | coverage | error among handled)")
    for tau in taus:
        t = dict(thr0); t[key] = tau
        m = ev.metrics(c, t, recs, labels, rb, env)
        err = "n/a" if m['resolved'] == 0 else f"{m['error_handled']:.1%}"
        print(f"  {tau:>3}: {m['resolved']:>3} | {m['coverage']:.1%} | {err}")

# 4. Escalation condition reported by the evidence check on tickets expected to resolve
hit = sorted(r['ticket_id'] for r in recs
             if (r.get('verify_out') or {}).get('escalation_condition_met')
             and labels[r['ticket_id']]['expected_action'] == 'resolve')
same = [t for t in hit if any(r['ticket_id'] == t and r['agent_out'].get('runbook_id') == labels[t]['runbook_id'] for r in recs)]
print("\nexpected resolve, check reports an escalation condition:", len(hit), "| same runbook as label:", len(same), same)
print("  different runbook:", sorted(set(hit) - set(same)))
