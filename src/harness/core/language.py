"""The languages a visitor's refusals and errors come in.

The website agent answers in these five and in English otherwise (its prompt says
so), and the guard picks one of them for every sentence the API gives a visitor
instead of an answer.
"""
from __future__ import annotations

from typing import Literal

Language = Literal["en", "es", "it", "fr", "de"]

LANGUAGES: tuple[Language, ...] = ("en", "es", "it", "fr", "de")
DEFAULT_LANGUAGE: Language = "en"
