"""The frontend style audit gate: ``.claude/scripts/style-check.py --check`` (#5796).

The gate holds the SPA's SCSS and templates at zero unmarked style-guide hits,
and a deliberate exception is marked beside its code as
``// style-ok(<rule>): <why>``.  What has to hold when nobody reads the output:
an unmarked hit fails; a marker excuses exactly the hit it sits beside and no
other; and a marker that has stopped excusing anything, names no rule, gives
no reason or names a rule with no legitimate hits fails too, so the
exceptions cannot outlive their code.

Every case runs on a throwaway source tree under ``tmp_path``; the real tree
is the gate's own business in ``run-tests.sh``.

Meta-group: the subject is repo tooling under ``.claude/scripts/``, loaded by
path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".claude" / "scripts" / "style-check.py"


def _load_gate():
    spec = importlib.util.spec_from_file_location("_style_check_gate", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gate = _load_gate()

TOKENS = ":root {\n  --space-md: 0.5rem;\n  --opacity-dim: 0.7;\n}\n"


@pytest.fixture
def src(tmp_path: Path) -> Path:
    root = tmp_path / "src"
    (root / "scss").mkdir(parents=True)
    (root / "scss" / "_variables.scss").write_text(TOKENS)
    return root


def write(src: Path, name: str, text: str) -> Path:
    path = src / "app" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def check(src: Path, capsys) -> tuple[int, str]:
    code = gate.main(["--check", "--src", str(src)])
    return code, capsys.readouterr().out


def test_a_clean_tree_passes_with_one_line(src, capsys):
    write(src, "a.component.scss", ".a {\n  padding: var(--space-md);\n}\n")
    code, out = check(src, capsys)
    assert code == 0
    assert out.strip().splitlines() == [
        "style audit OK: no unmarked findings (0 deliberate exceptions marked, across 0 rules)"
    ]


def test_an_unmarked_hit_fails_and_names_its_rule_key(src, capsys):
    write(src, "a.component.scss", ".a {\n  opacity: 0.7;\n}\n")
    code, out = check(src, capsys)
    assert code == 1
    assert "[dim-opacity]" in out
    assert "a.component.scss:2:" in out
    assert "style-ok(<key>)" in out  # the fix-it hint names the marker


def test_a_marker_on_the_line_excuses_that_hit(src, capsys):
    write(src, "a.component.scss", ".a {\n  opacity: 0.7;  // style-ok(dim-opacity): hover-brighten rest state\n}\n")
    code, out = check(src, capsys)
    assert code == 0, out
    assert "1 deliberate exceptions marked, across 1 rules" in out


def test_a_marker_on_its_own_line_excuses_the_line_below(src, capsys):
    write(
        src,
        "a.component.scss",
        ".a {\n  display: flex;\n  // style-ok(column-gap): a fill layout\n  flex-direction: column;\n}\n",
    )
    code, out = check(src, capsys)
    assert code == 0, out


def test_a_marker_excuses_only_its_own_rule(src, capsys):
    # The line trips raw-length; a marker naming another rule excuses nothing
    # and is itself stale.
    write(src, "a.component.scss", ".a {\n  padding: 10px;  // style-ok(dim-opacity): wrong rule\n}\n")
    result = gate.audit(src)
    raw = next(f for f in result.findings if f.key == "raw-length")
    assert len(raw.hits) == 1
    assert any("stale" in msg for _, _, msg in result.marker_problems)
    assert check(src, capsys)[0] == 1


def test_a_marker_does_not_reach_two_lines_down(src, capsys):
    write(
        src,
        "a.component.scss",
        ".a {\n  // style-ok(dim-opacity): too far away\n  color: inherit;\n  opacity: 0.7;\n}\n",
    )
    code, out = check(src, capsys)
    assert code == 1
    assert "[dim-opacity]" in out
    assert "is stale" in out


def test_a_marker_that_excuses_nothing_fails(src, capsys):
    write(src, "a.component.scss", ".a {\n  opacity: var(--opacity-dim);  // style-ok(dim-opacity): left behind\n}\n")
    code, out = check(src, capsys)
    assert code == 1
    assert "style-ok(dim-opacity) is stale" in out


def test_a_marker_that_names_no_rule_fails(src, capsys):
    write(src, "a.component.scss", ".a {\n  opacity: 0.7;  // style-ok(dim-opactiy): typo\n}\n")
    code, out = check(src, capsys)
    assert code == 1
    assert "style-ok(dim-opactiy) names no rule" in out
    assert "[dim-opacity]" in out  # the hit it meant to excuse is still reported


@pytest.mark.parametrize(
    "marker", ["// style-ok(dim-opacity)", "// style-ok(dim-opacity):", "// style-ok(dim-opacity):  "]
)
def test_a_marker_without_a_reason_fails(src, capsys, marker):
    write(src, "a.component.scss", f".a {{\n  opacity: 0.7;  {marker}\n}}\n")
    code, out = check(src, capsys)
    assert code == 1
    assert "gives no reason" in out


def test_a_rule_with_no_legitimate_hits_takes_no_marker(src, capsys):
    write(src, "a.component.scss", ".a {\n  color: var(--nowhere);  // style-ok(broken-var): trust me\n}\n")
    code, out = check(src, capsys)
    assert code == 1
    assert "takes no exceptions" in out
    assert "[broken-var]" in out


def test_a_template_marker_excuses_the_button_below(src, capsys):
    button = '<button [disabled]="!ready()">Go</button>\n'
    write(src, "a.component.html", button)
    assert check(src, capsys)[0] == 1
    write(src, "a.component.html", "<!-- style-ok(disabled-reason): its label says why -->\n" + button)
    code, out = check(src, capsys)
    assert code == 0, out


def test_a_block_comment_marker_works_in_scss(src, capsys):
    write(src, "a.component.scss", ".a {\n  opacity: 0.7; /* style-ok(dim-opacity): done-step dim */\n}\n")
    code, out = check(src, capsys)
    assert code == 0, out


def test_a_markers_own_words_raise_no_hit(src, capsys):
    # Without blanking, `#5500` in the reason would read as a hex color on the
    # same line, and `opacity: 0.7` as a dim-opacity hit.
    write(
        src,
        "a.component.scss",
        ".a {\n  padding: 0 10px;  // style-ok(raw-length): kept exact (#5500), unlike opacity: 0.7\n}\n",
    )
    code, out = check(src, capsys)
    assert code == 0, out


def test_the_report_exits_zero_and_lists_marked_hits_on_request(src, capsys):
    write(
        src, "a.component.scss", ".a {\n  opacity: 0.7;  // style-ok(dim-opacity): done-step dim\n  padding: 10px;\n}\n"
    )
    assert gate.main(["--src", str(src)]) == 0
    out = capsys.readouterr().out
    assert "a.component.scss:3:" in out
    assert "done-step dim" not in out
    assert gate.main(["--src", str(src), "--show-marked"]) == 0
    assert "done-step dim" in capsys.readouterr().out
