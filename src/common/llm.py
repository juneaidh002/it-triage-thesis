"""Role-based LLM access with caching.

Purpose
    One small place that every other script uses to talk to a large language model (LLM).
    Scripts never pick a model themselves; they ask for a *role* ("generation", "agent",
    "judge", "agent_local") and this file looks up which provider and model that role uses
    in configs/models.yaml. Keeping this in one file means the experiments can swap models
    without touching any other code, and every answer is cached so re-runs cost nothing.

      models = load_models()
      text = cached_call(models, "generation", system, user)

Inputs and outputs
    Reads:  configs/models.yaml (role -> provider, model, temperature, max_tokens, ...)
            .env in the project root (API keys; git-ignored, never printed)
    Writes: experiments/llm_cache/<sha256>.json  one file per real API call: text, token
            usage and latency, so cost and latency can be reported later without extra logging.
            experiments/usage_<YYYY-MM-DD>.json  how many real calls each role made today.

Called by / calls
    Called by: src/generation/generate_tickets.py, src/generation/audit_fit.py,
               src/agent/agent.py and src/agent/run_agent.py (through load_models / cached_call).
    Calls:     the `anthropic` or `openai` Python SDKs, depending on the provider in the config.

How to run it
    Check your setup (no API calls):  python src/common/llm.py --check
    Example output:
        role        provider   model                 key env             key set?
        generation  openai     gpt-4o-mini           OPENAI_API_KEY      yes
        agent       anthropic  claude-haiku-...      ANTHROPIC_API_KEY   yes
"""
import argparse, hashlib, json, os, re, time
import yaml

# Project root = two folders up from this file (src/common/llm.py -> project root).
# Using an absolute path means the script works no matter which folder you run it from.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Folder where every real LLM answer is saved, so the same question is never paid for twice.
CACHE = f"{ROOT}/experiments/llm_cache"

# Remembers, per role, the time of the last real API call (used to space calls out).
# Example: {"generation": 1732190000.5}
_last_call = {}


def _count_call(role, limit):
    """Count one real API call for today; stop before the daily limit is exceeded.

    Args:
        role: the role name, e.g. "generation".
        limit: max real calls allowed per day for this role (None or 0 = no limit).
    Returns:
        None. Raises RuntimeError when the limit has already been reached.
    Example:
        _count_call("generation", 1000)   # adds 1 to today's counter for "generation"
    """
    # One counter file per calendar day, e.g. experiments/usage_2026-11-21.json
    path = f"{ROOT}/experiments/usage_{time.strftime('%Y-%m-%d')}.json"
    data = {}
    # Load today's counts if the file already exists. Example content: {"generation": 42}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    n = data.get(role, 0)
    # Stop *before* making the call that would go over the free-tier budget.
    if limit and n >= limit:
        raise RuntimeError(f"Daily budget reached for role '{role}': {n} real API calls today (limit {limit}). "
                           "Cached results are kept. Run the same command again tomorrow.")
    # Record this call and save the counter straight away, so a crash does not lose the count.
    data[role] = n + 1
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def _load_dotenv(path=f"{ROOT}/.env"):
    """Read KEY=VALUE lines from .env (git-ignored) without overriding variables already set.

    Args:
        path: path to the .env file (default: project root).
    Returns:
        None. Values are put into os.environ.
    Example:
        A line  OPENAI_API_KEY="sk-..."  becomes os.environ["OPENAI_API_KEY"] = "sk-..."
    """
    # No .env file is fine: keys may already be set in the shell.
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        # Skip blank lines and comments; only lines with "=" are settings.
        if line and not line.startswith("#") and "=" in line:
            # Split on the first "=" only, so values may contain "=" themselves.
            k, v = line.split("=", 1)
            # setdefault: a variable already set in the shell wins over the .env file.
            # Surrounding quotes are removed: "abc" or 'abc' -> abc
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# Load the API keys once, as soon as any script imports this file.
_load_dotenv()


def load_models(path=None):
    """Load the role -> model settings from configs/models.yaml.

    Args:
        path: optional path to a different YAML file.
    Returns:
        dict, one entry per role.
    Example:
        load_models()["agent"]  ->  {"provider": "anthropic", "model": "...", "temperature": 0, ...}
    """
    return yaml.safe_load(open(path or f"{ROOT}/configs/models.yaml", encoding="utf-8"))


def _call_anthropic(r, system, user):
    """Send one request to Anthropic's API.

    Args:
        r: the role settings dict from models.yaml.
        system: system prompt (instructions for the model).
        user: user message (the actual task text).
    Returns:
        (text, usage) where usage = {"input_tokens": int, "output_tokens": int}.
    Example:
        _call_anthropic(models["agent"], "You are helpful.", "Hi")  ->  ("Hello!", {...})
    """
    # Imported here (not at the top) so the package is only needed if this provider is used.
    import anthropic
    # The config names the environment variable that holds the key; the key itself is never in code.
    client = anthropic.Anthropic(api_key=os.environ.get(r.get("api_key_env", "ANTHROPIC_API_KEY")))
    m = client.messages.create(model=r["model"], max_tokens=r["max_tokens"], temperature=r["temperature"],
                               system=system, messages=[{"role": "user", "content": user}])
    # Return the text plus token counts, which are needed for the cost analysis.
    return m.content[0].text, {"input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens}


def _call_openai(r, system, user):
    """Send one request to an OpenAI-compatible API (OpenAI itself, or a local server).

    Args:
        r: the role settings dict; may contain base_url (e.g. a localhost server) and extra_body.
        system: system prompt.
        user: user message.
    Returns:
        (text, usage) like _call_anthropic.
    Example:
        _call_openai(models["agent_local"], "You are helpful.", "Hi")  ->  ("Hello!", {...})
    """
    from openai import OpenAI
    # Local servers often need no key, so "none" is used as a harmless placeholder.
    client = OpenAI(api_key=os.environ.get(r.get("api_key_env", "OPENAI_API_KEY"), "none"), base_url=r.get("base_url"))
    # OpenAI-style APIs take the system prompt as the first message instead of a separate field.
    kwargs = dict(model=r["model"], max_tokens=r["max_tokens"], temperature=r["temperature"],
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    # extra_body passes server-specific options straight through (e.g. to turn off "thinking").
    if r.get("extra_body"):
        kwargs["extra_body"] = r["extra_body"]
    m = client.chat.completions.create(**kwargs)
    u = m.usage
    # Some servers return None as content; "or ''" turns that into an empty string.
    return m.choices[0].message.content or "", {"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens}


def _call_mock(r, system, user):
    """Fake provider for testing: returns a fixed JSON answer and costs nothing.

    Args:
        r, system, user: ignored.
    Returns:
        (json_text, {"input_tokens": 0, "output_tokens": 0})
    Example:
        _call_mock({}, "", "")[0]  ->  '{"subject": "mock subject", ...}'
    """
    # The answer contains the keys that the different callers look for, so every script can run.
    return json.dumps({"subject": "mock subject", "body": "mock body", "reply": "mock reply", "best_runbook": "unclear", "multi_user": False, "confidence": "low"}), {"input_tokens": 0, "output_tokens": 0}


# Maps the "provider" value in models.yaml to the function that calls it.
PROVIDERS = {"anthropic": _call_anthropic, "openai": _call_openai, "mock": _call_mock}


def clean_text(text):
    """Remove reasoning blocks that some models put before the answer.

    Args:
        text: raw model output (may be None).
    Returns:
        the text without <think>...</think> blocks, trimmed.
    Example:
        clean_text("<think>hmm</think> {\"a\": 1}")  ->  '{"a": 1}'
    """
    # re.S lets "." match newlines too, so multi-line thinking blocks are removed as well.
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _with_retry(fn, r, system, user, tries=5):
    """Call a provider function, retrying temporary errors with growing waits.

    Args:
        fn: one of the PROVIDERS functions.
        r, system, user: passed through to fn.
        tries: how many attempts in total.
    Returns:
        whatever fn returns: (text, usage).
    Example:
        _with_retry(_call_openai, r, "sys", "hi")   # waits 2s, 4s, 8s, ... on HTTP 429
    """
    for n in range(tries):
        try:
            return fn(r, system, user)
        except Exception as e:  # retry only on rate limits and temporary errors
            msg = str(e).lower()
            # Give up on the last try, or at once for real errors (bad key, bad request, ...).
            if n == tries - 1 or not any(k in msg for k in ("429", "rate limit", "timeout", "temporarily", "503", "502")):
                raise
            # Exponential back-off: wait 2, 4, 8, 16 seconds between tries.
            time.sleep(2 ** (n + 1))


def cached_call(models, role, system, user, refresh=False):
    """Ask the model for `role` a question, using the cache when possible.

    Args:
        models: the dict from load_models().
        role: which role to use, e.g. "generation" or "agent".
        system: system prompt.
        user: user message.
        refresh: True = delete any cached answer and ask the model again.
    Returns:
        the cleaned answer text (str).
    Example:
        cached_call(load_models(), "agent", "Reply in JSON.", "VPN down")  ->  '{"action": ...}'
    """
    r = models[role]
    # Guard against forgetting to fill in the config (mock needs no real model name).
    if r["model"] == "CHANGE_ME" and r["provider"] != "mock":
        raise RuntimeError(f"Set a model for role '{role}' in configs/models.yaml")
    # The cache key is a hash of everything that could change the answer.
    # Same role + model + settings + prompts -> same file name -> answer read from disk.
    key = hashlib.sha256(json.dumps([role, r["provider"], r["model"], r["temperature"], r["max_tokens"], system, user]).encode()).hexdigest()
    path = f"{CACHE}/{key}.json"
    if refresh and os.path.exists(path):
        os.remove(path)          # drop a cached answer that turned out to be unusable, then ask again
    # Cache hit: no API call, no cost, no delay.
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)["text"]
    t0 = time.time()
    # Count this real call against the daily budget (raises if the budget is used up).
    _count_call(role, r.get("max_requests_per_day"))
    # Optional spacing between real calls, for per-minute rate limits.
    # Example: min_interval_s = 4.5 keeps a role under 15 requests per minute.
    gap = r.get("min_interval_s", 0)
    if gap:
        wait = _last_call.get(role, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
    raw, usage = _with_retry(PROVIDERS[r["provider"]], r, system, user)
    _last_call[role] = time.time()
    text = clean_text(raw)
    # Save both the cleaned and the raw text, plus usage and latency, for later cost reports.
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"role": role, "provider": r["provider"], "model": r["model"], "text": text, "raw_text": raw, "usage": usage,
               "latency_s": round(time.time() - t0, 3), "created": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False)
    return text


def check(models):
    """Print a table of roles and warn about risky setups. Makes no API calls.

    Args:
        models: the dict from load_models().
    Returns:
        None (prints to the screen).
    Example:
        check(load_models())   # prints "generation  openai  gpt-4o-mini  OPENAI_API_KEY  yes"
    """
    print(f"{'role':<12}{'provider':<11}{'model':<22}{'key env':<20}key set?")
    for name, r in models.items():
        env = r.get("api_key_env", "-")
        # Mock and localhost servers need no key, so show "n/a"; otherwise only say yes/NO.
        # The key value itself is never printed.
        ok = "n/a" if r["provider"] == "mock" or (r.get("base_url") and "localhost" in str(r["base_url"])) else ("yes" if os.environ.get(env) else "NO")
        print(f"{name:<12}{r['provider']:<11}{r['model']:<22}{env:<20}{ok}")
        if r["model"] == "CHANGE_ME":
            print(f"  -> set a model for '{name}'")
    g, a, j = models.get("generation"), models.get("agent"), models.get("judge")
    # If the same model writes the tickets and solves them, it may find its own text too easy.
    if g and a and g["model"] != "CHANGE_ME" and (g["model"], g["provider"]) == (a["model"], a["provider"]):
        print("WARNING: generation and agent use the same model; results may look better than they are.")
    if g and a and g["model"] != "CHANGE_ME" and g["provider"] == a["provider"] and g["model"] != a["model"]:
        print("NOTE: generation and agent share a provider; different model families are better if you can afford it.")
    # A judge that is the agent's own model may be biased towards the agent's answers.
    if a and j and a["model"] != "CHANGE_ME" and (a["model"], a["provider"]) == (j["model"], j["provider"]):
        print("WARNING: judge is the same model as the agent; validate it against human labels.")


if __name__ == "__main__":
    # Command-line entry point. Only --check does something; it prints the setup table.
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    check(load_models(a.models))
