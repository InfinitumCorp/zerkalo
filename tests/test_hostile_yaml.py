"""A scenario file from someone else must be refused, not hang or crash the loader."""

import pytest

from zerkalo.config import ScenarioError, load_scenario

HEAD = "name: x\nproposition: p\n"


def _bomb(item: str, wrap: str) -> str:
    lines = [f"x0: &x0 {item}"]
    lines += [f"x{i}: &x{i} {wrap.format(','.join([f'*x{i - 1}'] * 10))}" for i in range(1, 10)]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "body, message",
    [
        ("seed_files: &a [*a]\n", "contains itself"),
        ("models: &m {agent: *m}\n", "contains itself"),
        (_bomb("[a,a,a,a,a,a,a,a,a,a]", "[{}]"), "values once its aliases are expanded"),
        (_bomb("{a: 1, b: 2}", "{{<<: [{}]}}"), "values once its aliases are expanded"),
        ("context: " + "[" * 5000 + "]" * 5000 + "\n", "nested"),
        ("x0: &x0 []\n" + "".join(f"x{i}: &x{i} [*x{i - 1}]\n" for i in range(1, 3000)), "levels deep"),
    ],
    ids=["self-list", "self-mapping", "alias-bomb", "merge-bomb", "deep-brackets", "deep-alias-chain"],
)
def test_hostile_yaml_is_refused(tmp_path, body, message):
    path = tmp_path / "scenario.yaml"
    path.write_text(HEAD + body, encoding="utf-8")
    with pytest.raises(ScenarioError, match=message):
        load_scenario(path)


def test_ordinary_anchors_and_merge_keys_still_load(tmp_path):
    path = tmp_path / "scenario.yaml"
    path.write_text(
        HEAD + "premise: &base {text: hello, reach: 0.2}\n"
        "variants:\n  - {<<: *base, label: B}\n  - {<<: *base, label: C, reach: 0.4}\n",
        encoding="utf-8",
    )
    sc = load_scenario(path)
    assert [(v.label, v.text, v.reach) for v in sc.variants] == [("B", "hello", 0.2), ("C", "hello", 0.4)]
