"""
Generate a synthetic response cache for offline/demo use.

Simulates realistic DeepSeek-R1 accuracy curves across difficulty tiers
WITHOUT any API calls. Uses MetaMathQA dataset if available, otherwise
falls back to synthetic arithmetic questions.

Usage:
    python reasonbudget_gym/data/generate_synthetic_cache.py
    # or from package root:
    python -m reasonbudget_gym.data.generate_synthetic_cache

Output: data/response_cache.json  (~500 questions × 5 budget tiers)
"""
import hashlib
import json
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Accuracy model (from task spec — based on real DeepSeek-R1 behaviour)
# ---------------------------------------------------------------------------
ACCURACY_TABLE = {
    #           50     100    200    400    800
    "gsm8k":     [0.85,  0.92,  0.95,  0.96,  0.97],
    "math_l1_l2":[0.55,  0.70,  0.80,  0.88,  0.92],
    "math_l3":   [0.25,  0.40,  0.55,  0.70,  0.80],
    "math_l4_l5":[0.08,  0.15,  0.30,  0.50,  0.65],
}
BUDGET_TIERS = [50, 100, 200, 400, 800]
N_QUESTIONS   = 500
EVAL_FRACTION = 0.1
SEED          = 42

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_qid(text: str, idx: int) -> str:
    h = hashlib.md5(f"{idx}:{text}".encode()).hexdigest()[:12]
    return f"q_{h}"


def _infer_difficulty(item: dict) -> str:
    source = item.get("type", "").lower()
    if "gsm" in source or "grade" in source:
        return "gsm8k"
    resp = item.get("response", "")
    n = len(resp.split())
    if n < 80:   return "gsm8k"
    if n < 150:  return "math_l1_l2"
    if n < 250:  return "math_l3"
    return "math_l4_l5"


def _extract_answer(response: str) -> str:
    import re
    for pat in [r"[Tt]he answer is[:\s]+([^\n.]+)", r"####\s*(.+)", r"=\s*([^\n]+)$"]:
        m = re.search(pat, response)
        if m:
            return m.group(1).strip()
    lines = [l.strip() for l in response.split("\n") if l.strip()]
    return lines[-1] if lines else "unknown"


def _load_questions(n: int):
    try:
        from datasets import load_dataset
        ds = load_dataset("meta-math/MetaMathQA", split="train", trust_remote_code=True)
        items = list(ds.select(range(min(n, len(ds)))))
        questions = []
        for idx, item in enumerate(items):
            qtext = item.get("query", f"Question {idx}")
            answer = _extract_answer(item.get("response", ""))
            diff = _infer_difficulty(item)
            questions.append((_make_qid(qtext, idx), qtext, answer, diff))
        print(f"  Loaded {len(questions)} questions from MetaMathQA")
        return questions
    except Exception as e:
        print(f"  Dataset unavailable ({e}), using synthetic questions")
        return _synthetic_questions(n)


def _synthetic_questions(n: int):
    """Pure-Python fallback — no external deps."""
    rng = random.Random(SEED)
    templates = [
        ("If {a} people each have {b} apples, how many apples total?", lambda a,b,c: a*b),
        ("What is {a} + {b} * {c}?",                                    lambda a,b,c: a+b*c),
        ("A car travels at {a} km/h for {b} hours. Distance?",           lambda a,b,c: a*b),
        ("Solve: {a}x = {b}. What is x?",                                lambda a,b,c: b//a if a else 0),
    ]
    difficulties = ["gsm8k", "math_l1_l2", "math_l3", "math_l4_l5"]
    out = []
    for i in range(n):
        a, b, c = rng.randint(2, 20), rng.randint(1, 15), rng.randint(1, 10)
        tmpl, fn = templates[i % len(templates)]
        q = tmpl.format(a=a, b=b, c=c)
        ans = str(fn(a, b, c))
        diff = difficulties[i % len(difficulties)]
        out.append((_make_qid(q, i), q, ans, diff))
    return out


# ---------------------------------------------------------------------------
# Cache generation
# ---------------------------------------------------------------------------

def generate_cache(output_path: str = None):
    if output_path is None:
        # Resolve relative to this file's parent directory
        output_path = str(Path(__file__).parent / "response_cache.json")

    rng = random.Random(SEED)
    print(f"Generating synthetic cache ({N_QUESTIONS} questions × {len(BUDGET_TIERS)} tiers)...")
    questions = _load_questions(N_QUESTIONS)

    entries = {}
    for qid, qtext, answer, difficulty in questions:
        entries[qid] = {}
        acc_curve = ACCURACY_TABLE[difficulty]
        for tier_idx, tier in enumerate(BUDGET_TIERS):
            p_correct = acc_curve[tier_idx]
            correct = rng.random() < p_correct
            # tokens_used: 70-95% of budget with some noise
            used = int(tier * rng.uniform(0.70, 0.95))
            entries[qid][str(tier)] = {
                "answer": answer if correct else "unknown",
                "was_correct": correct,
                "tokens_used": used,
                "response_text": "[synthetic cache entry]",
            }

    n_eval = int(len(questions) * EVAL_FRACTION)
    eval_ids = [qid for qid, *_ in questions[-n_eval:]]

    cache = {"entries": entries, "eval_ids": eval_ids}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(cache, f)

    n_correct = sum(
        1 for qdata in entries.values()
        for entry in qdata.values() if entry["was_correct"]
    )
    total = len(entries) * len(BUDGET_TIERS)
    print(f"  Written: {output_path}")
    print(f"  Questions: {len(entries)}  |  Overall accuracy: {n_correct/total:.1%}")
    print(f"  Eval holdout: {len(eval_ids)} questions")
    return output_path


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    generate_cache(path)
