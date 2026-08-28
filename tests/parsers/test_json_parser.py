import json
import random
import string
import time
from typing import Any

import pytest

from promptpipe.core.exceptions import LLMFrameworkError, OutputParsingError
from promptpipe.core.language_model import LLMResult
from promptpipe.parsers.json_parser import (
    JSONOutputParser,
    JsonOutputParser,
    _matching_index,
    extract_json,
)


class TestExtractJSON:
    def test_nested_objects_with_arrays(self) -> None:
        text = 'Prefix {"name": "Alice", "tags": ["a", "b"]} Suffix'
        assert extract_json(text) == {"name": "Alice", "tags": ["a", "b"]}

    def test_nested_arrays_with_objects(self) -> None:
        text = 'Prefix [{"a": 1}] Suffix'
        assert extract_json(text) == [{"a": 1}]

    def test_deeply_nested_mixed_structures(self) -> None:
        text = (
            "Here is the config: "
            '{"app": {"servers": [{"host": "127.0.0.1", "ports": [80, 443]}], "debug": false}} '
            "End of config"
        )
        assert extract_json(text) == {
            "app": {
                "servers": [{"host": "127.0.0.1", "ports": [80, 443]}],
                "debug": False,
            }
        }

    def test_array_of_arrays_and_objects(self) -> None:
        text = 'Data: [[1, 2], {"x": [{"y": "foo"}]}] End'
        assert extract_json(text) == [[1, 2], {"x": [{"y": "foo"}]}]

    def test_strings_with_brackets_and_escaped_quotes(self) -> None:
        text = 'prefix {"code": "if (x) { return \\"}\\"; }", "ok": true} suffix'
        assert extract_json(text) == {"code": 'if (x) { return "}"; }', "ok": True}

    def test_escaped_backslashes_in_strings(self) -> None:
        text = 'Path: {"filepath": "C:\\\\Windows\\\\System32\\\\", "exists": true}'
        assert extract_json(text) == {
            "filepath": "C:\\Windows\\System32\\",
            "exists": True,
        }

    def test_markdown_fenced_json_blocks(self) -> None:
        text = '```json\n[\n  {"id": 1, "name": "Alice"},\n  {"id": 2, "name": "Bob"}\n]\n```'
        assert extract_json(text) == [
            {"id": 1, "name": "Alice"},
            {"id": 2, "name": "Bob"},
        ]

    def test_empty_objects_and_arrays(self) -> None:
        assert extract_json("Prose {} more prose") == {}
        assert extract_json("Prose [] more prose") == []
        assert extract_json("[[], [{}], [[[]]]]") == [[], [{}], [[[]]]]

    def test_json_primitives_types_and_unicode(self) -> None:
        text = (
            'Data: {"unicode": "日本語 🌟", "null_val": null, "flag": true, '
            '"pi": 3.14159, "neg": -42}'
        )
        res = extract_json(text)
        assert res["unicode"] == "日本語 🌟"
        assert res["null_val"] is None
        assert res["flag"] is True
        assert res["pi"] == 3.14159
        assert res["neg"] == -42

    def test_fallback_skips_invalid_balanced_regions(self) -> None:
        text = 'Prose with {not: a valid json object} followed by {"valid": 42}'
        assert extract_json(text) == {"valid": 42}

    def test_parsing_error_on_invalid_json(self) -> None:
        raw = "Not a JSON string at all"
        with pytest.raises(OutputParsingError) as exc_info:
            extract_json(raw)
        assert exc_info.value.raw_output == raw

    def test_parsing_error_on_unclosed_bracket(self) -> None:
        with pytest.raises(OutputParsingError):
            extract_json('Prefix {"unclosed": [1, 2')

    def test_parsing_error_on_mismatched_brackets(self) -> None:
        with pytest.raises(OutputParsingError):
            extract_json('Prefix {"mismatched": [1, 2}')


class TestExtractJSONBoundaryAndStress:
    """Boundary, stress, and adversarial test suite derived from Challenger 1."""

    def test_deeply_nested_dict_200_levels(self) -> None:
        """Verify extraction of 200-level nested dictionary wrapped in prose."""
        depth = 200
        nested_dict: dict[str, Any] = {"val": "leaf"}
        for i in range(depth):
            nested_dict = {f"k_{i}": nested_dict}
        text = f"LLM Output:\n{json.dumps(nested_dict)}\nEnd."
        assert extract_json(text) == nested_dict

    def test_deeply_nested_list_200_levels(self) -> None:
        """Verify extraction of 200-level nested list wrapped in prose."""
        depth = 200
        nested_list: list[Any] = ["bottom"]
        for _ in range(depth):
            nested_list = [nested_list]
        text = f"Result: {json.dumps(nested_list)} done."
        assert extract_json(text) == nested_list

    def test_alternating_dict_list_nesting_100_levels(self) -> None:
        """Verify alternating dictionary and list nesting up to 100 levels."""
        alt: Any = 42
        for i in range(100):
            if i % 2 == 0:
                alt = {"level": alt}
            else:
                alt = [alt, f"extra_{i}"]
        text = f"Mixed nesting: {json.dumps(alt)}"
        assert extract_json(text) == alt

    def test_broad_dictionary_and_list_scale(self) -> None:
        """Verify parsing large flat structures (2000 keys and 5000 list items)."""
        broad_dict = {f"key_{i}": f"value_{i}" for i in range(2000)}
        text_dict = f"Start {json.dumps(broad_dict)} Finish"
        assert extract_json(text_dict) == broad_dict

        broad_list = [f"item_{i}" for i in range(5000)]
        text_list = f"Start {json.dumps(broad_list)} Finish"
        assert extract_json(text_list) == broad_list

    @pytest.mark.parametrize(
        ("raw_snippet", "expected"),
        [
            ('{"brackets": "{{{[[[}}]]]}"}', {"brackets": "{{{[[[}}]]]}"}),
            ('{"closing_first": "} ] { ["}', {"closing_first": "} ] { ["}),
            (
                '{"nested_syntax": "function() { if (x[0]) { return {}; } }" }',
                {"nested_syntax": "function() { if (x[0]) { return {}; } }"},
            ),
            (
                '{"escaped_quotes": "He said \\"Hello\\""}',
                {"escaped_quotes": 'He said "Hello"'},
            ),
            (
                '{"escaped_backslash": "path\\\\to\\\\file"}',
                {"escaped_backslash": "path\\to\\file"},
            ),
            (
                '{"trailing_escaped_backslash": "C:\\\\"}',
                {"trailing_escaped_backslash": "C:\\"},
            ),
            ('{"odd_slashes_and_quote": "\\\\\\""}', {"odd_slashes_and_quote": '\\"'}),
            ('{"even_slashes": "\\\\\\\\"}', {"even_slashes": "\\\\"}),
            ('{"slashes_and_braces": "\\\\}\\\\}"}', {"slashes_and_braces": "\\}\\}"}),
            (
                '{"slashes_and_brackets": "\\\\]\\\\]"}',
                {"slashes_and_brackets": "\\]\\]"},
            ),
            (
                '{"fake_json_string": "{\\"a\\": [1, 2, {\\"b\\": 3}]}"}',
                {"fake_json_string": '{"a": [1, 2, {"b": 3}]}'},
            ),
            ('{"unicode_escape": "\\u007b\\u007d"}', {"unicode_escape": "{}"}),
            (
                '{"emoji_and_cjk": "🎉 🚀 こんにちは 世界 🌟"}',
                {"emoji_and_cjk": "🎉 🚀 こんにちは 世界 🌟"},
            ),
            (
                '{"newlines_and_tabs": "line1\\nline2\\tcol2\\r\\nline3"}',
                {"newlines_and_tabs": "line1\nline2\tcol2\r\nline3"},
            ),
        ],
    )
    def test_adversarial_string_escapes_and_syntax(
        self, raw_snippet: str, expected: dict[str, Any]
    ) -> None:
        """Verify extraction with complex escapes, quotes, and bracket literals."""
        prose = f"Prefix before JSON: {raw_snippet} and some suffix."
        assert extract_json(prose) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                'Here is the response:\n```json\n{"status": "ok", "code": 200}\n```\nDone',
                {"status": "ok", "code": 200},
            ),
            ("Output:\n```\n[1, 2, 3, 4]\n```\n", [1, 2, 3, 4]),
            ('```json   \n{"a": 1}   \n```', {"a": 1}),
        ],
    )
    def test_markdown_code_fences_variations(
        self, text: str, expected: dict[str, Any] | list[Any]
    ) -> None:
        """Verify extraction from standard, bare, and whitespace-padded code fences."""
        assert extract_json(text) == expected

    def test_markdown_fenced_json_with_inner_code_fences(self) -> None:
        """Verify extraction when JSON string values contain markdown backtick blocks."""
        inner_code = '```python\nprint("hello")\n```'
        payload = {"snippet": inner_code, "count": 1}
        text = f"```json\n{json.dumps(payload)}\n```"
        assert extract_json(text) == payload

    def test_multiple_markdown_code_blocks_fallback(self) -> None:
        """Verify fallback when first code block is non-JSON prose and second is valid."""
        text = (
            "First block:\n```\nNot json at all\n```\n"
            'Second block:\n```json\n{"recovered": true}\n```'
        )
        assert extract_json(text) == {"recovered": True}

    def test_unbalanced_brackets_in_surrounding_prose(self) -> None:
        """Verify extraction when prose contains extraneous unbalanced brackets."""
        text = 'Here is } and { and [ and ] before {"real": 123} and more prose'
        assert extract_json(text) == {"real": 123}

    def test_invalid_balanced_regions_before_valid_json(self) -> None:
        """Verify non-JSON balanced regions (e.g. math/citations) are skipped."""
        text = (
            "Note: {x + y = z} and [citation 1, 2] followed by "
            '{"actual_data": [10, 20]}'
        )
        assert extract_json(text) == {"actual_data": [10, 20]}

    def test_first_valid_json_selected_among_multiple(self) -> None:
        """Verify that the first valid JSON structure is returned when multiple exist."""
        text = 'First data: {"first": 1} and second data: {"second": 2}'
        assert extract_json(text) == {"first": 1}

    def test_prose_with_embedded_quotes_and_brackets(self) -> None:
        """Verify prose with quoted bracketed phrases before valid JSON."""
        text = 'The model said "I cannot do {that}" but here is {"solution": "done"}'
        assert extract_json(text) == {"solution": "done"}

    def test_multiline_array_of_objects_in_prose(self) -> None:
        """Verify multiline array of objects surrounded by formatted prose."""
        text = (
            "Results:\n[\n"
            '  {"id": 1, "name": "item1"},\n'
            '  {"id": 2, "name": "item2"}\n'
            "]\n(2 items returned)"
        )
        assert extract_json(text) == [
            {"id": 1, "name": "item1"},
            {"id": 2, "name": "item2"},
        ]

    @pytest.mark.parametrize(
        "invalid_input",
        [
            "",
            "   \n\t  ",
            "I cannot fulfill this request.",
            'Prefix {"key": [1, 2, 3',
            'Prefix {"key": [1, 2, 3}}',
            "Output: {'key': 'value'}",
            'Output: {"key": 1,}',
        ],
    )
    def test_malformed_inputs_raise_output_parsing_error(
        self, invalid_input: str
    ) -> None:
        """Verify malformed, unclosed, or invalid JSON inputs raise OutputParsingError."""
        with pytest.raises(OutputParsingError):
            extract_json(invalid_input)

    def test_property_based_random_json_extraction(self) -> None:
        """Deterministic property-based fuzz test across 100 randomized JSON trees."""
        rng = random.Random(42)

        def _generate_random_node(depth: int = 0) -> Any:
            if depth > 4:
                choice = rng.randint(0, 4)
                if choice == 0:
                    return rng.randint(-10000, 10000)
                if choice == 1:
                    return round(rng.uniform(-1000, 1000), 4)
                if choice == 2:
                    chars = (
                        string.ascii_letters
                        + string.digits
                        + " { } [ ] \\ \" ' \n \t 🎉 "
                    )
                    return "".join(rng.choices(chars, k=rng.randint(0, 20)))
                if choice == 3:
                    return rng.choice([True, False, None])
                return ""

            if rng.choice([True, False]):
                k_count = rng.randint(1, 4)
                d = {}
                for i in range(k_count):
                    key = f"k_{i}_" + "".join(rng.choices(string.ascii_letters, k=4))
                    d[key] = _generate_random_node(depth + 1)
                return d

            item_count = rng.randint(1, 4)
            return [_generate_random_node(depth + 1) for _ in range(item_count)]

        for _ in range(100):
            data = _generate_random_node()
            if not isinstance(data, (dict, list)):
                data = {"payload": data}

            json_str = json.dumps(data)
            prefix = "".join(
                rng.choices(string.ascii_letters + " !?.,\n", k=rng.randint(0, 30))
            )
            suffix = "".join(
                rng.choices(string.ascii_letters + " !?.,\n", k=rng.randint(0, 30))
            )
            full_text = f"{prefix}\n{json_str}\n{suffix}"
            assert extract_json(full_text) == data

    def test_pathological_inputs_performance(self) -> None:
        """Verify fast execution on pathological inputs and large payloads."""
        # 1. 2000 unclosed braces
        pathological_unclosed = "{" * 2000
        t0 = time.perf_counter()
        with pytest.raises(OutputParsingError):
            extract_json(pathological_unclosed)
        assert time.perf_counter() - t0 < 0.5

        # 2. Long prose prefix (10k chars) with valid JSON
        long_prose = ("This is a long sentence with some words. " * 250) + (
            '{"final_key": "success"}'
        )
        t0 = time.perf_counter()
        assert extract_json(long_prose) == {"final_key": "success"}
        assert time.perf_counter() - t0 < 0.2

        # 3. Large payload (100k+ chars, 1500 items)
        large_payload = [
            {"index": i, "data": "x" * 50, "valid": True} for i in range(1500)
        ]
        large_json_str = "Prefix prose: " + json.dumps(large_payload) + " Suffix prose."
        t0 = time.perf_counter()
        assert extract_json(large_json_str) == large_payload
        assert time.perf_counter() - t0 < 0.5


class TestMatchingIndex:
    def test_matching_index_bounds_and_invalid(self) -> None:
        assert _matching_index("{}", -1) == -1
        assert _matching_index("{}", 10) == -1
        assert _matching_index("abc", 0) == -1

    def test_matching_index_simple_pairs(self) -> None:
        assert _matching_index("{}", 0) == 1
        assert _matching_index("[]", 0) == 1
        assert _matching_index("prefix {foo} suffix", 7) == 11

    def test_matching_index_nested(self) -> None:
        text = '{"a": [1, 2]}'
        assert _matching_index(text, 0) == len(text) - 1
        assert _matching_index(text, 6) == 11

    def test_matching_index_mismatched(self) -> None:
        assert _matching_index("{[}]", 0) == -1
        assert _matching_index("[{]}", 0) == -1


class TestMatchingIndexBoundaryAndStress:
    """Direct stress and edge-case unit tests for _matching_index."""

    def test_matching_index_adversarial_literals_and_escapes(self) -> None:
        """Verify _matching_index with complex string escapes and brackets."""
        t1 = '{"a": "}", "b": "]"}'
        assert _matching_index(t1, 0) == len(t1) - 1

        t2 = '["[", "{", "}", "]"]'
        assert _matching_index(t2, 0) == len(t2) - 1

        t3 = '{"msg": "escaped \\" quote and \\\\ backslash"}'
        assert _matching_index(t3, 0) == len(t3) - 1

    def test_matching_index_unclosed_and_offsets(self) -> None:
        """Verify _matching_index bounds, unclosed brackets, and offsets."""
        assert _matching_index("", 0) == -1
        assert _matching_index("{{{", 0) == -1
        assert _matching_index("[[[", 0) == -1
        assert _matching_index("abc {def} ghi", 4) == 8
        assert _matching_index("abc [def] ghi", 4) == 8
        assert _matching_index("{[1, 2]}", 0) == 7
        assert _matching_index("{[1, 2]}", 1) == 6


class TestJSONOutputParser:
    def test_alias_json_output_parser(self) -> None:
        assert JsonOutputParser is JSONOutputParser

    def test_invoke_valid_dict(self) -> None:
        parser = JSONOutputParser()
        result = LLMResult(
            content='Prefix {"name": "Alice", "tags": ["a", "b"]} Suffix'
        )
        assert parser.invoke(result) == {"name": "Alice", "tags": ["a", "b"]}

    def test_invoke_valid_list(self) -> None:
        parser = JSONOutputParser()
        result = LLMResult(content='Output: [{"id": 1}, {"id": 2}] Done')
        assert parser.invoke(result) == [{"id": 1}, {"id": 2}]

    def test_invoke_invalid_raises_llm_framework_error(self) -> None:
        parser = JSONOutputParser()
        with pytest.raises(LLMFrameworkError):
            parser.invoke(LLMResult(content="Not JSON"))
