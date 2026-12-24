import pytest
from pydantic import BaseModel

from cppagent.llm.structured import extract_json_object, parse_structured, schema_instructions


class _Foo(BaseModel):
    value: int
    name: str


def test_extract_json_object_plain():
    assert extract_json_object('{"a": 1}') == '{"a": 1}'


def test_extract_json_object_strips_markdown_fence():
    text = '```json\n{"a": 1}\n```'
    assert extract_json_object(text) == '{"a": 1}'


def test_extract_json_object_finds_outer_braces_in_prose():
    text = 'Sure! Here is the result:\n{"a": 1}\nHope that helps.'
    assert extract_json_object(text) == '{"a": 1}'


def test_parse_structured_success():
    obj = parse_structured('{"value": 5, "name": "x"}', _Foo)
    assert obj == _Foo(value=5, name="x")


def test_parse_structured_invalid_json_raises():
    with pytest.raises(Exception):
        parse_structured("not json at all", _Foo)


def test_parse_structured_schema_mismatch_raises():
    with pytest.raises(Exception):
        parse_structured('{"value": "not an int", "name": "x"}', _Foo)


def test_schema_instructions_embeds_schema():
    text = schema_instructions(_Foo)
    assert "value" in text
    assert "name" in text
