"""A very large integer in an edited file or a reply must not end in an OverflowError or ValueError traceback."""

import json

import pytest

from zerkalo import feed_rank, history, provider_config, schemas
from zerkalo.config import ScenarioError, load_scenario
from zerkalo.export import _posts
from zerkalo.rundata import RunDataError, _is_number, read_json

TOO_BIG_FOR_FLOAT = 10**400
TOO_LONG_TO_PARSE = "1" + "0" * 5000


def test_a_huge_integer_is_not_a_usable_run_number():
    assert not _is_number(TOO_BIG_FOR_FLOAT)
    assert not _is_number(-TOO_BIG_FOR_FLOAT)
    assert history._percent(TOO_BIG_FOR_FLOAT) == "?"
    assert history._percent(float("inf")) == "?"
    assert history._percent(0.5) == "50%"


def test_a_run_file_with_an_unparseably_long_integer_is_reported_as_damaged(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text('{"a": %s}' % TOO_LONG_TO_PARSE, encoding="utf-8")
    with pytest.raises(RunDataError, match="not valid JSON"):
        read_json(path, dict)


@pytest.mark.parametrize("priority", [str(TOO_BIG_FOR_FLOAT), '"1e999"'])
def test_a_provider_with_a_huge_priority_is_skipped_with_a_warning(priority):
    text = ('[{"name": "a", "kind": "openai", "baseUrl": "https://x.test/v1", "smart": ["m"], "priority": %s}]'
            % priority)
    warnings = []
    assert provider_config.parse_specs(text, warn=warnings.append) == []
    assert "priority must be" in warnings[0]


def test_model_output_helpers_accept_a_huge_integer():
    assert schemas.clamp(TOO_BIG_FOR_FLOAT) == 1.0
    assert schemas.clamp(-TOO_BIG_FOR_FLOAT) == -1.0
    assert schemas.clamp(TOO_BIG_FOR_FLOAT, 0, 1) == 1
    assert schemas.Stakeholder.model_validate(
        {"name": TOO_BIG_FOR_FLOAT, "role": "r", "likely_position": "p"}).name == str(TOO_BIG_FOR_FLOAT)


def test_a_huge_ranking_weight_is_a_clear_error():
    with pytest.raises(ValueError, match="must be a number"):
        feed_rank._num(TOO_BIG_FOR_FLOAT, "weight", "reply")


@pytest.mark.parametrize("value", [TOO_LONG_TO_PARSE, "2024-13-01"])
def test_a_scenario_value_yaml_cannot_construct_is_a_scenario_error(tmp_path, value):
    path = tmp_path / "scenario.yaml"
    path.write_text(f"name: x\nrounds: {value}\n", encoding="utf-8")
    with pytest.raises(ScenarioError, match="invalid value"):
        load_scenario(path)


def test_a_post_line_with_an_unparseably_long_integer_names_the_line(tmp_path):
    (tmp_path / "posts.jsonl").write_text('{"round": %s}\n' % TOO_LONG_TO_PARSE, encoding="utf-8")
    with pytest.raises(RunDataError, match="line 1 is not valid JSON"):
        _posts(tmp_path)
