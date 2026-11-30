"""Lightweight out-of-vocabulary scoring for log events and sequences."""

import re
from pathlib import Path
from typing import Any, Iterable, List, Optional, Set, Union

import joblib

from src.preprocessing.parser import parse_log_line


_TOKEN_RE = re.compile(r"<[^>]+>|[\w.$:/-]+", flags=re.UNICODE)


class OOVDetector:
    """Detect novel message tokens and event templates from normal logs.

    ``fit`` accepts an iterable of log lines, event dictionaries containing a
    ``raw_text`` or ``message`` field, or iterables of those values. It never
    reads labels or any test data; callers choose the normal training input.
    """

    FORMAT_VERSION = 1

    def __init__(self, lowercase: bool = True):
        self.lowercase = bool(lowercase)
        self.vocabulary: Set[str] = set()
        self.known_templates: Set[str] = set()
        self.is_fitted = False

    def _extract_text(self, item: Any) -> Optional[str]:
        if isinstance(item, str):
            return item
        if isinstance(item, dict):
            value = item.get("raw_text")
            if value is None:
                value = item.get("message")
            return value if isinstance(value, str) else None
        return None

    def _tokens(self, message: str) -> List[str]:
        tokens = _TOKEN_RE.findall(message)
        return [token.lower() for token in tokens] if self.lowercase else tokens

    def _parse(self, log_line: str) -> dict:
        return parse_log_line(log_line)

    def _template_key(self, template: str) -> str:
        return template.lower() if self.lowercase else template

    def fit(self, normal_sequences: Iterable[Any]) -> "OOVDetector":
        """Learn vocabulary and templates using the supplied normal logs only."""
        vocabulary: Set[str] = set()
        templates: Set[str] = set()
        if normal_sequences is None:
            normal_sequences = ()

        for item in normal_sequences:
            # A string is one log event, not a sequence of characters.
            if isinstance(item, (str, dict)):
                items = (item,)
            else:
                try:
                    items = iter(item)
                except TypeError:
                    items = (item,)
            for event in items:
                text = self._extract_text(event)
                if not text or not text.strip():
                    continue
                parsed = self._parse(text)
                message = parsed.get("message", "")
                template = parsed.get("template", "")
                vocabulary.update(self._tokens(message))
                if template:
                    templates.add(self._template_key(template))

        self.vocabulary = vocabulary
        self.known_templates = templates
        self.is_fitted = True
        return self

    def score_one(self, log_line: Any) -> dict:
        """Return token novelty ratio and whether the event template is new."""
        text = self._extract_text(log_line)
        if not self.is_fitted:
            raise RuntimeError("OOVDetector must be fitted or loaded before scoring")
        if not text or not text.strip():
            return {"unseen_token_ratio": 0.0, "unseen_template": False}

        parsed = self._parse(text)
        tokens = self._tokens(parsed.get("message", ""))
        unseen_ratio = (sum(token not in self.vocabulary for token in tokens) / len(tokens)) if tokens else 0.0
        template = parsed.get("template", "")
        unseen_template = bool(template) and self._template_key(template) not in self.known_templates
        return {
            "unseen_token_ratio": float(unseen_ratio),
            "unseen_template": bool(unseen_template),
        }

    def score_sequence(self, log_lines: Iterable[Any]) -> dict:
        """Aggregate event novelty over a sequence, with empty input scoring zero."""
        if not self.is_fitted:
            raise RuntimeError("OOVDetector must be fitted or loaded before scoring")
        if log_lines is None:
            log_lines = ()
        if isinstance(log_lines, (str, dict)):
            log_lines = (log_lines,)
        try:
            scores = [self.score_one(line) for line in log_lines]
        except TypeError:
            scores = []
        if not scores:
            return {
                "unseen_token_ratio": 0.0,
                "unseen_template_ratio": 0.0,
                "score": 0.0,
                "event_scores": [],
            }
        token_ratio = sum(row["unseen_token_ratio"] for row in scores) / len(scores)
        template_ratio = sum(row["unseen_template"] for row in scores) / len(scores)
        return {
            "unseen_token_ratio": float(token_ratio),
            "unseen_template_ratio": float(template_ratio),
            "score": float((token_ratio + template_ratio) / 2.0),
            "event_scores": scores,
        }

    def save(self, path: Union[str, Path]) -> None:
        """Persist learned sets and configuration using the repository's joblib convention."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an OOVDetector before fitting")
        joblib.dump({
            "format_version": self.FORMAT_VERSION,
            "lowercase": self.lowercase,
            "vocabulary": self.vocabulary,
            "known_templates": self.known_templates,
        }, Path(path))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "OOVDetector":
        """Restore a saved detector without fitting it again."""
        state = joblib.load(Path(path))
        if not isinstance(state, dict) or state.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported or invalid OOV model file")
        detector = cls(lowercase=state["lowercase"])
        detector.vocabulary = set(state["vocabulary"])
        detector.known_templates = set(state["known_templates"])
        detector.is_fitted = True
        return detector
