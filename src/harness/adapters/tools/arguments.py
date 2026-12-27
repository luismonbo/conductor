"""A tool's arguments as a pydantic model.

One definition gives both what the model is shown (`parameters_of`, the JSON Schema for
`ToolSpec.parameters`) and what `run()` accepts (`parse_arguments`), so the schema and the
check cannot drift. It lives here because core/ imports only the standard library. A
schema built from configuration (a collection `enum`) stays hand-written.
"""
from __future__ import annotations

from typing import Annotated, Any, TypeVar

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    StringConstraints,
    ValidationError,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_core import ErrorDetails

from harness.core.tools.base import ToolError

# A required text argument: a blank one counts as missing, and the blanks around it go.
NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _input_names(name: str, field: FieldInfo) -> set[str]:
    """The keys a call may send a field under: its name, its alias, each name an alias offers."""
    alias = field.validation_alias
    if isinstance(alias, AliasChoices):
        aliased = {choice for choice in alias.choices if isinstance(choice, str)}
    elif isinstance(alias, str):
        aliased = {alias}
    else:
        aliased = set()
    return {name, *aliased}


class ToolArguments(BaseModel):
    """Base of a tool's argument model.

    An optional argument the model leaves out, or sends as null (small models do), takes
    its default. A required one sent as null is refused as missing, unless its type allows
    null. Unknown arguments are ignored.
    Describe each field with `Field(description=...)`: that text is shown to the model, a
    docstring on the model is not.
    """

    # hide_input_in_errors: the text of the ValidationError that a ToolError chains to would
    # otherwise repeat the values the model sent, into any log that prints the cause. Its
    # locations (argument names, dict keys) stay in it.
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)

    @model_validator(mode="before")
    @classmethod
    def _null_means_default(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        optional = {
            key
            for name, field in cls.model_fields.items()
            if not field.is_required()
            for key in _input_names(name, field)
        }
        return {
            key: value for key, value in data.items() if value is not None or key not in optional
        }


_Arguments = TypeVar("_Arguments", bound=ToolArguments)

# The places pydantic sets a title: the model, each of its properties, each nested model.
_SCHEMAS_BY_NAME = ("properties", "$defs")


def parameters_of(model: type[ToolArguments]) -> dict[str, Any]:
    """`model`'s JSON Schema as the model is shown it, for `ToolSpec.parameters`.

    pydantic puts a `title` on every schema (the class name, the field names) and a
    model's docstring as its `description`. Both would ride along with every request and
    say nothing the tool's description and the fields' descriptions do not.
    """
    return _clean(model.model_json_schema())


def _clean(schema: dict[str, Any]) -> dict[str, Any]:
    """`schema` without titles, and without the description of a model (its docstring).

    Walks only where pydantic sets a title, so a field named `title`, or a default that
    has a `title` key, stays.
    """
    dropped = {"title", "description"} if "properties" in schema else {"title"}
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in dropped:
            continue
        if key in _SCHEMAS_BY_NAME:
            cleaned[key] = {name: _clean(sub) for name, sub in value.items()}
        else:
            cleaned[key] = value
    return cleaned


# How many problems a refusal lists: pydantic reports every one, and a long list of bad
# items would fill the model's context with them.
_MAX_PROBLEMS = 5


def parse_arguments(model: type[_Arguments], arguments: dict[str, Any]) -> _Arguments:
    """`arguments` as a `model`, or a ToolError that names each bad argument and why.

    pydantic's own message repeats what was sent; this one never does. It names only the
    model's own arguments and the position of a list item, never a key the call chose.
    """
    try:
        return model.model_validate(arguments)
    except ValidationError as exc:
        errors = exc.errors(include_url=False)
        problems = [_problem(model, error) for error in errors[:_MAX_PROBLEMS]]
        if len(errors) > _MAX_PROBLEMS:
            problems.append(f"and {len(errors) - _MAX_PROBLEMS} more")
        raise ToolError(f"invalid arguments: {'; '.join(problems)}") from exc


def _problem(model: type[ToolArguments], error: ErrorDetails) -> str:
    """One refusal, in words that hold no part of what was sent."""
    loc = error["loc"]
    if not loc:
        if error["type"] == "model_type":
            return "the arguments must be an object"
        return "the arguments are not valid together"
    top, *rest = loc
    known = {key for name, field in model.model_fields.items() for key in _input_names(name, field)}
    if top not in known:
        return "an argument the tool does not take is not allowed"  # extra="forbid"
    # The argument's name and the position of a list item are the model's own words. What
    # follows them is a nested field or a key the call chose, so the problem is reported
    # at the argument that holds it.
    positions = _leading_positions(rest)
    name = ".".join(str(part) for part in [top, *positions])
    if len(rest) > len(positions):
        return f"{name} is invalid"
    return f"{name} {_reason(error, on_the_argument=not rest)}"


def _leading_positions(parts: list[int | str]) -> list[int]:
    positions: list[int] = []
    for part in parts:
        if not isinstance(part, int):
            break
        positions.append(part)
    return positions


# The error types that state a bound, with the key of the bound in their context.
_BOUNDS = {
    "greater_than_equal": ("ge", "at least"),
    "less_than_equal": ("le", "at most"),
    "greater_than": ("gt", "greater than"),
    "less_than": ("lt", "less than"),
}


def _reason(error: ErrorDetails, *, on_the_argument: bool) -> str:
    """Why an argument (or an item of it) is refused, in words that hold nothing of what
    was sent."""
    kind = error["type"]
    context = error.get("ctx", {})
    if kind == "missing" or (on_the_argument and error["input"] is None):
        return "is required"
    if kind == "string_too_short":
        minimum = context["min_length"]
        return "is required" if minimum == 1 else f"must have at least {minimum} characters"
    if kind == "string_too_long":
        return f"must have at most {context['max_length']} characters"
    if kind.startswith("int_"):
        return "must be a whole number"
    if kind == "finite_number":
        return "must be a finite number"
    if kind.startswith("float_"):
        return "must be a number"
    if kind == "string_type":
        return "must be text"
    if kind.startswith("bool_"):
        return "must be true or false"
    if kind in ("literal_error", "enum"):
        return f"must be {context['expected']}"
    if kind in _BOUNDS:
        key, words = _BOUNDS[kind]
        return f"must be {words} {_bound(context[key])}"
    return "is invalid"


def _bound(value: Any) -> str:
    """A bound as it was written: 0 and not 0.0, a whole number never in exponent form, a
    date as its text."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)
