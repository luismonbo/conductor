"""A tool's arguments as a pydantic model: the schema the model reads and the check run()
applies come from one definition, so the two cannot drift.

A bad call reaches the model as a ToolError (ToolRegistry.dispatch), so its text names
each bad argument and why, and never repeats what the model sent.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

import pytest
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from harness.adapters.tools.arguments import (
    NonBlankText,
    ToolArguments,
    parameters_of,
    parse_arguments,
)
from harness.core.tools.base import ToolError


class _Search(ToolArguments):
    query: NonBlankText = Field(description="What to look for")
    limit: int = Field(default=5, ge=1, le=20, description="How many")
    order: Literal["newest", "oldest"] = "newest"


class _Outer(ToolArguments):
    inner: _Search


class _Window(ToolArguments):
    start: int
    end: int

    @model_validator(mode="after")
    def _ordered(self):
        if self.end < self.start:
            raise ValueError(f"end {self.end} is before start {self.start}")
        return self


class _Flags(ToolArguments):
    verbose: bool
    ratio: float = Field(default=0.5, gt=0, lt=1)
    weight: float = Field(default=1.0, allow_inf_nan=False)
    tags: list[str] = []


class _Ranges(ToolArguments):
    big: int = Field(default=0, le=1_000_000)
    exact: int = Field(default=0, le=1_048_576)
    half: float = Field(default=1.0, ge=0.5)
    since: date = Field(default=date(2024, 1, 1), ge=date(2020, 1, 1))


class _Lengths(ToolArguments):
    name: str = Field(default="abcd", min_length=3, max_length=5)


class _Colour(Enum):
    red = "red"
    blue = "blue"


class _Paint(ToolArguments):
    colour: _Colour = _Colour.red


class _Aliased(ToolArguments):
    top_k: int = Field(default=3, alias="topK")
    from_: str = Field(default="start", validation_alias=AliasChoices("from", "since"))


class _RequiredAlias(ToolArguments):
    from_: str = Field(alias="from")


class _Strict(ToolArguments):
    model_config = ConfigDict(extra="forbid")
    name: str


class _Maps(ToolArguments):
    scores: dict[str, int] = {}
    ids: list[int] = []


class _Titled(ToolArguments):
    title: str = Field(description="The note's title")
    meta: dict[str, str] = {"title": "x"}


class _Item(BaseModel):
    """An item of the order."""

    name: str


class _Order(ToolArguments):
    """The arguments of the order tool."""

    items: list[_Item]
    note: str | None = None


class _Nullable(ToolArguments):
    note: str | None


class _Group(BaseModel):
    tags: list[int]


class _Groups(ToolArguments):
    groups: list[_Group]


# --- What the model reads -------------------------------------------------------------


def test_the_schema_is_the_models_without_titles():
    assert parameters_of(_Search) == {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "description": "What to look for"},
            "limit": {
                "type": "integer", "minimum": 1, "maximum": 20, "default": 5,
                "description": "How many",
            },
            "order": {"type": "string", "enum": ["newest", "oldest"], "default": "newest"},
        },
        "required": ["query"],
    }


def test_a_field_named_title_keeps_its_place_in_the_schema():
    properties = parameters_of(_Titled)["properties"]

    assert properties["title"] == {"type": "string", "description": "The note's title"}


def test_a_default_that_has_a_title_key_is_kept_as_it_is():
    properties = parameters_of(_Titled)["properties"]

    assert properties["meta"]["default"] == {"title": "x"}


def test_a_nested_model_is_described_without_titles_or_docstrings():
    assert parameters_of(_Order) == {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": {"$ref": "#/$defs/_Item"}},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        },
        "required": ["items"],
        "$defs": {
            "_Item": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            }
        },
    }


def test_an_aliased_argument_is_shown_under_its_alias():
    assert list(parameters_of(_Aliased)["properties"]) == ["topK", "from"]


# --- What run() accepts ---------------------------------------------------------------


def test_valid_arguments_become_the_model():
    parsed = parse_arguments(_Search, {"query": "tea", "limit": 7, "order": "oldest"})

    assert parsed.model_dump() == {"query": "tea", "limit": 7, "order": "oldest"}


def test_an_omitted_optional_argument_takes_its_default():
    parsed = parse_arguments(_Search, {"query": "tea"})

    assert parsed.model_dump() == {"query": "tea", "limit": 5, "order": "newest"}


def test_a_null_optional_argument_takes_its_default():
    # Small models send null for an optional parameter.
    parsed = parse_arguments(_Search, {"query": "tea", "limit": None, "order": None})

    assert parsed.model_dump() == {"query": "tea", "limit": 5, "order": "newest"}


def test_a_required_argument_whose_type_allows_null_keeps_the_null():
    parsed = parse_arguments(_Nullable, {"note": None})

    assert parsed.note is None


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        pytest.param({"topK": None}, {"top_k": 3, "from_": "start"}, id="alias"),
        pytest.param({"from": None}, {"top_k": 3, "from_": "start"}, id="first-choice-of-an-alias"),
        pytest.param({"since": None}, {"top_k": 3, "from_": "start"}, id="second-choice"),
        pytest.param({"topK": 7, "from": "x"}, {"top_k": 7, "from_": "x"}, id="values"),
    ],
)
def test_an_aliased_argument_is_read_under_its_alias_and_null_means_its_default(
    arguments, expected
):
    parsed = parse_arguments(_Aliased, arguments)

    assert parsed.model_dump() == expected


def test_a_null_inside_a_nested_object_takes_that_objects_default():
    parsed = parse_arguments(_Outer, {"inner": {"query": "tea", "limit": None}})

    assert parsed.inner.limit == 5


def test_an_unknown_argument_is_ignored():
    parsed = parse_arguments(_Search, {"query": "tea", "colour": "green"})

    assert parsed.model_dump() == {"query": "tea", "limit": 5, "order": "newest"}


def test_a_query_is_kept_without_the_blanks_around_it():
    parsed = parse_arguments(_Search, {"query": "  tea  "})

    assert parsed.query == "tea"


@pytest.mark.parametrize("limit", [1, 20])
def test_a_limit_at_either_end_of_its_range_is_accepted(limit):
    parsed = parse_arguments(_Search, {"query": "tea", "limit": limit})

    assert parsed.limit == limit


@pytest.mark.parametrize("name", ["abc", "abcde"])
def test_a_text_at_either_end_of_its_length_is_accepted(name):
    parsed = parse_arguments(_Lengths, {"name": name})

    assert parsed.name == name


# --- What the model is told when a call is refused -------------------------------------


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param({}, "invalid arguments: query is required", id="missing"),
        pytest.param({"query": None}, "invalid arguments: query is required", id="null"),
        pytest.param({"query": ""}, "invalid arguments: query is required", id="empty"),
        pytest.param({"query": "   "}, "invalid arguments: query is required", id="blank"),
        pytest.param({"query": 5}, "invalid arguments: query must be text", id="not-text"),
        pytest.param(
            {"query": "x", "limit": "many"},
            "invalid arguments: limit must be a whole number", id="not-a-number",
        ),
        pytest.param(
            {"query": "x", "limit": [3]},
            "invalid arguments: limit must be a whole number", id="a-list",
        ),
        pytest.param(
            {"query": "x", "limit": 3.5},
            "invalid arguments: limit must be a whole number", id="a-fraction",
        ),
        pytest.param(
            {"query": "x", "limit": float("inf")},
            "invalid arguments: limit must be a finite number", id="infinity",
        ),
        pytest.param(
            {"query": "x", "limit": float("nan")},
            "invalid arguments: limit must be a finite number", id="nan",
        ),
        pytest.param(
            {"query": "x", "limit": 0}, "invalid arguments: limit must be at least 1", id="below",
        ),
        pytest.param(
            {"query": "x", "limit": 21}, "invalid arguments: limit must be at most 20", id="above",
        ),
        pytest.param(
            {"query": "x", "order": "sideways"},
            "invalid arguments: order must be 'newest' or 'oldest'", id="not-a-choice",
        ),
        pytest.param(
            {"limit": "many"},
            "invalid arguments: query is required; limit must be a whole number",
            id="two-problems",
        ),
    ],
)
def test_a_bad_argument_is_explained_by_name_and_reason(arguments, message):
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Search, arguments)

    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param(
            {"verbose": "maybe"}, "invalid arguments: verbose must be true or false", id="bool",
        ),
        pytest.param(
            {"verbose": True, "ratio": "x"},
            "invalid arguments: ratio must be a number", id="float",
        ),
        pytest.param(
            {"verbose": True, "ratio": 0},
            "invalid arguments: ratio must be greater than 0", id="above-an-open-start",
        ),
        pytest.param(
            {"verbose": True, "ratio": 1},
            "invalid arguments: ratio must be less than 1", id="below-an-open-end",
        ),
        pytest.param(
            {"verbose": True, "weight": float("nan")},
            "invalid arguments: weight must be a finite number", id="not-finite",
        ),
        pytest.param(
            {"verbose": True, "tags": [1]},
            "invalid arguments: tags.0 must be text", id="an-item-of-a-list",
        ),
        pytest.param(
            {"verbose": True, "tags": [None]},
            "invalid arguments: tags.0 must be text", id="a-null-item-of-a-list",
        ),
        pytest.param(
            {"verbose": True, "tags": "tea"},
            "invalid arguments: tags is invalid", id="a-kind-of-error-with-no-wording-of-its-own",
        ),
    ],
)
def test_a_bad_flag_or_number_is_explained_by_name_and_reason(arguments, message):
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Flags, arguments)

    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param(
            {"big": 1_000_001}, "invalid arguments: big must be at most 1000000", id="a-round-bound",
        ),
        pytest.param(
            {"exact": 2_000_000},
            "invalid arguments: exact must be at most 1048576", id="a-bound-with-many-digits",
        ),
        pytest.param(
            {"half": 0.25}, "invalid arguments: half must be at least 0.5", id="a-fractional-bound",
        ),
        pytest.param(
            {"since": "2019-06-01"},
            "invalid arguments: since must be at least 2020-01-01", id="a-date-bound",
        ),
    ],
)
def test_a_bound_is_stated_as_it_was_written(arguments, message):
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Ranges, arguments)

    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("name", "message"),
    [
        pytest.param("ab", "invalid arguments: name must have at least 3 characters", id="short"),
        pytest.param("abcdef", "invalid arguments: name must have at most 5 characters", id="long"),
    ],
)
def test_a_text_outside_its_length_is_explained_by_its_bound(name, message):
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Lengths, {"name": name})

    assert str(raised.value) == message


def test_a_value_outside_an_enum_is_explained_by_the_values_allowed():
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Paint, {"colour": "sideways"})

    assert str(raised.value) == "invalid arguments: colour must be 'red' or 'blue'"


def test_a_missing_aliased_argument_is_named_by_its_alias():
    with pytest.raises(ToolError) as raised:
        parse_arguments(_RequiredAlias, {})

    assert str(raised.value) == "invalid arguments: from is required"


@pytest.mark.parametrize("arguments", [[1, 2], "text", None], ids=repr)
def test_arguments_that_are_not_an_object_are_refused_as_a_whole(arguments):
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Search, arguments)

    assert str(raised.value) == "invalid arguments: the arguments must be an object"


def test_a_refusal_by_a_check_across_arguments_is_worded_without_the_checks_text():
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Window, {"start": 41, "end": 7})

    assert str(raised.value) == "invalid arguments: the arguments are not valid together"


def test_a_nested_object_sent_as_text_is_refused_not_a_crash():
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Outer, {"inner": "text"})

    assert str(raised.value) == "invalid arguments: inner is invalid"


@pytest.mark.parametrize(
    ("model", "arguments", "message"),
    [
        pytest.param(
            _Outer, {"inner": {"query": "x", "limit": "many"}},
            "invalid arguments: inner is invalid", id="in-an-object",
        ),
        pytest.param(
            _Maps, {"scores": {"a": "x"}}, "invalid arguments: scores is invalid", id="in-a-dict",
        ),
    ],
)
def test_a_problem_inside_an_object_is_reported_at_the_argument_that_holds_it(
    model, arguments, message
):
    with pytest.raises(ToolError) as raised:
        parse_arguments(model, arguments)

    assert str(raised.value) == message


def test_an_argument_the_tool_does_not_take_is_refused_without_naming_it():
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Strict, {"name": "x", "SECRET-KEY": 1})

    assert str(raised.value) == (
        "invalid arguments: an argument the tool does not take is not allowed"
    )


def test_an_argument_the_tool_does_not_take_is_refused_even_when_sent_as_null():
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Strict, {"name": "x", "other": None})

    assert str(raised.value) == (
        "invalid arguments: an argument the tool does not take is not allowed"
    )


def test_a_problem_inside_an_item_is_reported_at_the_items_position_only():
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Groups, {"groups": [{"tags": [1, "x"]}]})

    assert str(raised.value) == "invalid arguments: groups.0 is invalid"


_FIVE = (
    "ids.0 must be a whole number; ids.1 must be a whole number; ids.2 must be a whole number; "
    "ids.3 must be a whole number; ids.4 must be a whole number"
)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        pytest.param(5, f"invalid arguments: {_FIVE}", id="at-the-most-that-is-listed"),
        pytest.param(6, f"invalid arguments: {_FIVE}; and 1 more", id="one-over"),
        pytest.param(8, f"invalid arguments: {_FIVE}; and 3 more", id="three-over"),
    ],
)
def test_no_more_than_five_problems_are_listed(bad, message):
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Maps, {"ids": ["x"] * bad})

    assert str(raised.value) == message


_SENT_VALUES = [
    pytest.param(_Search, {"query": "x", "limit": "SECRET"}, "SECRET", id="unparsable-number"),
    pytest.param(_Search, {"query": "x", "order": "SECRET"}, "SECRET", id="not-a-choice"),
    pytest.param(_Search, {"query": ["SECRET"]}, "SECRET", id="wrong-type"),
    pytest.param(_Search, {"query": "x", "limit": 987654}, "987654", id="out-of-range"),
    pytest.param(_Search, {"query": "x", "limit": 3.14159}, "3.14159", id="a-fraction"),
    pytest.param(_Flags, {"verbose": True, "tags": "SECRET"}, "SECRET", id="no-wording"),
    pytest.param(_Flags, {"verbose": True, "tags": ["a", 123456]}, "123456", id="in-a-list"),
    pytest.param(_Maps, {"scores": {"a": "SECRET"}}, "SECRET", id="a-value-of-a-dict"),
    pytest.param(_Ranges, {"since": "SECRET"}, "SECRET", id="an-unparsable-date"),
]

# Keys the call chose: pydantic's own text names them (its `loc`), the message must not.
_SENT_KEYS = [
    pytest.param(_Maps, {"scores": {"SECRET-KEY": "x"}}, "SECRET-KEY", id="a-key-of-a-dict"),
    pytest.param(_Strict, {"name": "x", "SECRET-KEY": 1}, "SECRET-KEY", id="an-unknown-key"),
    pytest.param(_Outer, {"inner": {"query": 5, "SECRET-KEY": 1}}, "SECRET-KEY", id="nested"),
]


@pytest.mark.parametrize(("model", "arguments", "sent"), _SENT_VALUES + _SENT_KEYS)
def test_the_message_never_repeats_what_was_sent(model, arguments, sent):
    with pytest.raises(ToolError) as raised:
        parse_arguments(model, arguments)

    assert sent not in str(raised.value)


@pytest.mark.parametrize(("model", "arguments", "sent"), _SENT_VALUES)
def test_the_chained_validation_error_does_not_hold_a_value_that_was_sent(model, arguments, sent):
    with pytest.raises(ToolError) as raised:
        parse_arguments(model, arguments)

    assert sent not in str(raised.value.__cause__)


def test_the_message_is_chained_to_the_validation_error():
    with pytest.raises(ToolError) as raised:
        parse_arguments(_Search, {})

    assert isinstance(raised.value.__cause__, ValidationError)
