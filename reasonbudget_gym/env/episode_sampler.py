"""Sample episodes (sequences of questions) from the dataset."""
import hashlib
import random
from pathlib import Path
from typing import List

from .config import EnvConfig
from .models import QuestionMeta


# Difficulty label heuristics based on dataset origin
_DIFFICULTY_LEVELS = ["gsm8k", "math_l1_l2", "math_l3", "math_l4_l5"]


def _infer_difficulty(item: dict) -> str:
    """Heuristically assign difficulty from MetaMathQA metadata."""
    source = item.get("type", "").lower()
    query = item.get("query", "")

    if "gsm" in source or "grade" in source:
        return "gsm8k"

    # Use a simple proxy: length of the chain of thought as difficulty signal
    response = item.get("response", "")
    cot_len = len(response.split())
    if cot_len < 80:
        return "gsm8k"
    elif cot_len < 150:
        return "math_l1_l2"
    elif cot_len < 250:
        return "math_l3"
    else:
        return "math_l4_l5"


def _extract_answer(response: str) -> str:
    """Extract the final answer from a MetaMathQA response."""
    # MetaMathQA answers follow "The answer is X" or "#### X"
    import re
    patterns = [
        r"[Tt]he answer is[:\s]+([^\n.]+)",
        r"####\s*(.+)",
        r"=\s*([^\n]+)$",
    ]
    for pat in patterns:
        m = re.search(pat, response)
        if m:
            return m.group(1).strip()
    # Fallback: last non-empty line
    lines = [l.strip() for l in response.split("\n") if l.strip()]
    return lines[-1] if lines else "unknown"


def _make_question_id(text: str, idx: int) -> str:
    h = hashlib.md5(f"{idx}:{text}".encode()).hexdigest()[:12]
    return f"q_{h}"


class EpisodeSampler:
    """Loads questions from MetaMathQA and provides episode batches."""

    def __init__(self, config: EnvConfig, split: str = "train"):
        self.config = config
        self.rng = random.Random(config.seed)
        self._questions: List[QuestionMeta] = []
        self._loaded = False
        self._split = split

    def _resolve_cache_path(self) -> Path:
        return self._resolve_project_path(self.config.cache_path)

    def _resolve_project_path(self, relative_path: str) -> Path:
        path = Path(relative_path)
        if path.is_absolute():
            return path

        pkg_root = Path(__file__).resolve().parent.parent
        package_relative = pkg_root / relative_path
        cwd_relative = Path.cwd() / relative_path
        if package_relative.exists() or not cwd_relative.exists():
            return package_relative
        return cwd_relative

    def _load_bundled_questions(self) -> List[dict]:
        """Return deterministic synthetic questions that align with the shipped cache."""
        from ..data.generate_synthetic_cache import _synthetic_questions

        questions = []
        for qid, qtext, answer, difficulty in _synthetic_questions(self.config.max_cache_questions):
            questions.append({
                "question_id": qid,
                "query": qtext,
                "answer": answer,
                "difficulty": difficulty,
            })
        return questions

    def _apply_embeddings(self, embeddings) -> None:
        for question, embedding in zip(self._questions, embeddings):
            question.embedding = [float(x) for x in embedding]

    def _load_embeddings(self) -> None:
        import numpy as np

        if not self._questions:
            return

        expected_shape = (len(self._questions), self.config.embedding_dim)
        embeddings_path = self._resolve_project_path(self.config.embedding_cache_path)

        if embeddings_path.exists():
            try:
                cached = np.load(embeddings_path)
                if cached.shape == expected_shape:
                    self._apply_embeddings(cached)
                    return
            except Exception:
                pass

        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.config.embedding_model)
            texts = [question.question_text for question in self._questions]
            embeddings = np.asarray(
                model.encode(texts, show_progress_bar=False),
                dtype=np.float32,
            )
            if embeddings.shape != expected_shape:
                return
            embeddings_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(embeddings_path, embeddings)
            self._apply_embeddings(embeddings)
        except Exception:
            # Fall back to zero embeddings when the model is unavailable.
            return

    def _load(self):
        if self._loaded:
            return

        cache_path = self._resolve_cache_path()
        if self.config.solver_type == "cached" and cache_path.exists():
            items = self._load_bundled_questions()
        else:
            try:
                from datasets import load_dataset

                ds = load_dataset(
                    self.config.dataset_name,
                    split=self._split,
                    trust_remote_code=True,
                )
                # Limit to first max_cache_questions for speed
                items = list(ds.select(range(min(self.config.max_cache_questions, len(ds)))))
            except Exception:
                # Offline fallback: generate synthetic questions
                items = self._synthetic_questions(self.config.max_cache_questions)

        self._questions = []
        for idx, item in enumerate(items):
            qtext = item.get("query", item.get("question", f"Question {idx}"))
            response = item.get("response", item.get("answer", ""))
            answer = _extract_answer(response)
            difficulty = item.get("difficulty", _infer_difficulty(item))
            qid = item.get("question_id", _make_question_id(qtext, idx))
            # Embedding is a zero-vector placeholder; real embedding done lazily
            self._questions.append(QuestionMeta(
                question_id=qid,
                question_text=qtext,
                ground_truth=answer,
                difficulty=difficulty,
                embedding=[0.0] * self.config.embedding_dim,
            ))
        self._load_embeddings()
        self._loaded = True

    def _synthetic_questions(self, n: int) -> List[dict]:
        """Generate synthetic questions when dataset is unavailable."""
        templates = [
            ("If a train travels at {v} km/h for {t} hours, how far does it go?", "{r}"),
            ("What is {a} + {b} * {c}?", "{r}"),
            ("Solve for x: {a}x + {b} = {c}", "{r}"),
            ("A store sells apples for ${p} each. How much do {n} apples cost?", "${r}"),
        ]
        items = []
        rng = random.Random(42)
        difficulties = ["gsm8k", "math_l1_l2", "math_l3", "math_l4_l5"]
        for i in range(n):
            tmpl, ans_tmpl = templates[i % len(templates)]
            a, b, c = rng.randint(1, 20), rng.randint(1, 10), rng.randint(1, 15)
            v, t, p, nn = rng.randint(60, 200), rng.randint(1, 10), rng.randint(1, 5), rng.randint(2, 20)
            r = a + b * c
            query = tmpl.format(v=v, t=t, a=a, b=b, c=c, p=p, n=nn)
            answer = str(r)
            diff = difficulties[i % len(difficulties)]
            # Fake CoT length based on difficulty
            cot_lengths = {"gsm8k": 50, "math_l1_l2": 120, "math_l3": 200, "math_l4_l5": 300}
            fake_cot = " word" * cot_lengths[diff]
            items.append({"query": query, "response": f"{fake_cot} The answer is {answer}", "type": diff})
        return items

    def sample_episode(self) -> List[QuestionMeta]:
        """Sample a sequence of questions_per_episode questions."""
        self._load()
        return self.rng.choices(self._questions, k=self.config.questions_per_episode)

    def get_all_questions(self) -> List[QuestionMeta]:
        self._load()
        return list(self._questions)
