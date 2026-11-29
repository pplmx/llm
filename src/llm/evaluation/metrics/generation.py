from importlib import import_module
from typing import override

from llm.evaluation.metrics.base import BaseMetric


def _require_aligned(predictions: list, references: list, metric_name: str) -> None:
    """Reject a predictions/references length mismatch with a usable message.

    ``zip(..., strict=True)`` already refuses to silently truncate, but the
    error a user sees is ``zip() argument 2 is shorter than argument 1`` — it
    names neither the metric nor the arrays, and says nothing about the
    evaluation path that produced them. The mismatch originates upstream (a
    ``predict`` returning fewer rows than ``prepare_data``), so the message has
    to point there.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"{metric_name}: predictions and references must be aligned, got "
            f"{len(predictions)} prediction(s) and {len(references)} reference(s). "
            "This usually means the task's predict() dropped rows (e.g. filtering "
            "malformed samples) without dropping the matching references."
        )


class RougeMetric(BaseMetric):
    """ROUGE metric for generation tasks.

    Requires the ``rouge-score`` package, available via the ``[eval]`` extra
    (``pip install llm[eval]``).

    The ``rouge_score`` import is deferred to :meth:`compute` (and the
    scorer is built lazily on first use) so the class can be instantiated
    on hosts without ``rouge-score`` installed — the same soft-dependency
    contract as :class:`BleuMetric` and :class:`ChrFMetric`.
    """

    name = "rouge"

    def __init__(self, rouge_types=None):
        self.rouge_types = rouge_types or ["rouge1", "rouge2", "rougeL"]
        self._scorer = None

    @staticmethod
    def _build_scorer(rouge_types: list[str]):
        """Import ``rouge_score`` lazily and build a ``RougeScorer``.

        Raises:
            ImportError: with an actionable install hint if
                ``rouge-score`` is not installed.
        """
        try:
            # Read the submodule off the parent package first so callers
            # can patch ``rouge_score`` in sys.modules (test contract),
            # falling back to a real submodule import on first use.
            rouge_module = import_module("rouge_score")
            rouge_scorer = rouge_module.__dict__.get("rouge_scorer") or import_module("rouge_score.rouge_scorer")
        except ImportError as exc:
            raise ImportError(
                "rouge-score is an optional evaluation dependency. Install with `pip install 'llm[eval]'`."
            ) from exc
        return rouge_scorer.RougeScorer(rouge_types, use_stemmer=True)

    @override
    def compute(self, predictions: list, references: list) -> dict:
        # Empty inputs — nothing to score, and we shouldn't require the
        # optional dependency just to short-circuit. Every sibling metric
        # reports ``0.0`` on empty input (``BleuMetric`` -> ``{"bleu": 0.0}``,
        # ``AccuracyMetric``/``F1Metric`` -> 0.0); an empty ``{}`` made the
        # per-dimension keys silently vanish from eval output and consumers
        # doing ``results["rouge-1"]`` hit a KeyError (FINDING 5).
        if not predictions:
            return {t.replace("rouge", "rouge-").lower(): 0.0 for t in self.rouge_types}

        if self._scorer is None:
            self._scorer = self._build_scorer(self.rouge_types)

        _require_aligned(predictions, references, self.name)
        results = {}
        for pred, ref in zip(predictions, references, strict=True):
            scores = self._scorer.score(ref, pred)
            for rouge_type in self.rouge_types:
                key = rouge_type.replace("rouge", "rouge-").lower()
                if key not in results:
                    results[key] = []
                results[key].append(scores[rouge_type].fmeasure)

        return {k: sum(v) / len(v) for k, v in results.items()}


class BleuMetric(BaseMetric):
    """BLEU metric for generation tasks.

    Requires the ``sacrebleu`` package, available via the ``[eval]`` extra
    (``pip install llm[eval]``).  The import is deferred to :meth:`compute`
    so the class can be instantiated on hosts without ``sacrebleu``
    installed — the same soft-dependency contract as
    :class:`RougeMetric`.
    """

    name = "bleu"

    @override
    def compute(self, predictions: list, references: list) -> dict:
        # Empty inputs — nothing to score, and we shouldn't require the
        # optional dependency just to short-circuit. sacrebleu raises a raw
        # IndexError on an EMPTY reference corpus (not just an empty
        # predictions list), so guard both sides. Matches the
        # ``0.0`` convention of :class:`AccuracyMetric` / :class:`F1Metric`.
        if not predictions or not references:
            return {"bleu": 0.0}

        _require_aligned(predictions, references, self.name)

        try:
            sacrebleu = import_module("sacrebleu")
        except ImportError as exc:
            raise ImportError(
                "sacrebleu is an optional evaluation dependency. Install with `pip install 'llm[eval]'`."
            ) from exc

        # ONE reference STREAM holding every sentence, not one stream per
        # sentence. sacrebleu reads the outer list as "reference index" and the
        # inner list as "sentences", so ``[[r] for r in references]`` declares N
        # streams of length 1 — it then only scores the sentences the FIRST
        # stream covers and silently drops the rest. Measured on a two-sentence
        # corpus: ``sys_len`` was 6 (the first sentence alone) instead of 11, and
        # the score read 37.99 where the true corpus BLEU is 33.76. Any corpus
        # with more than one sentence was scoring its first sentence only.
        refs = [list(references)]
        bleu = sacrebleu.corpus_bleu(predictions, refs)
        return {"bleu": bleu.score}


class ChrFMetric(BaseMetric):
    """chrF metric for generation tasks.

    Requires the ``sacrebleu`` package, available via the ``[eval]`` extra
    (``pip install llm[eval]``).  The import is deferred to :meth:`compute`
    so the class can be instantiated on hosts without ``sacrebleu``
    installed — the same soft-dependency contract as
    :class:`RougeMetric`.
    """

    name = "chrf"

    @override
    def compute(self, predictions: list, references: list) -> dict:
        # Empty inputs — nothing to score, and we shouldn't require the
        # optional dependency just to short-circuit. sacrebleu raises a raw
        # IndexError on an EMPTY reference corpus (not just an empty
        # predictions list), so guard both sides. Matches the
        # ``0.0`` convention of :class:`AccuracyMetric` / :class:`F1Metric`.
        if not predictions or not references:
            return {"chrf": 0.0}

        _require_aligned(predictions, references, self.name)

        try:
            sacrebleu = import_module("sacrebleu")
        except ImportError as exc:
            raise ImportError(
                "sacrebleu is an optional evaluation dependency. Install with `pip install 'llm[eval]'`."
            ) from exc

        # One reference STREAM (see the note in ``BleuMetric.compute``): the
        # per-sentence nesting made sacrebleu score only the first sentence's
        # worth of the corpus.
        refs = [list(references)]
        chrf = sacrebleu.corpus_chrf(predictions, refs)
        return {"chrf": chrf.score}
