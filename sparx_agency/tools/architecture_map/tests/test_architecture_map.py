"""The map must follow the code: nothing missing, calls and imports found, and stale tables refused."""
from __future__ import annotations

import re

import pytest

from sparx_agency.tools.architecture_map import blocks, generate
from sparx_agency.tools.architecture_map.outline import read_outline


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _items(outline):
    return {item.name: item for item in outline.items}


def test_calls_are_found_through_self_a_base_class_and_super(tmp_path):
    path = _write(tmp_path, "m.py", '''
def helper(): pass
class Base:
    def step(self): helper()
    def shared(self): pass
class Child(Base):
    def step(self):
        super().step()
        self.shared()
        self.other.unknown()
''')
    items = _items(read_outline(path, tmp_path))
    assert items["Base"].children[0].uses == {("helper",)}
    assert items["Child"].uses == {("Base",)}
    assert items["Child"].children[0].uses == {("Base", "step"), ("Base", "shared")}


def test_a_property_and_its_setter_are_one_box(tmp_path):
    path = _write(tmp_path, "m.py", '''
class A:
    @property
    def x(self): return 1
    @x.setter
    def x(self, value): pass
''')
    assert [m.name for m in _items(read_outline(path, tmp_path))["A"].children] == ["x"]


def test_an_import_through_a_package_reaches_the_file_that_defines_the_name(tmp_path, monkeypatch):
    _write(tmp_path, "pkg/a/__init__.py", "from .impl import Thing\n")
    _write(tmp_path, "pkg/a/impl.py", "class Thing: pass\n")
    _write(tmp_path, "pkg/b/user.py", "def f():\n    from pkg.a import Thing\n")
    monkeypatch.setattr(blocks, "BLOCKS", {"a": ("pkg/a",), "b": ("pkg/b",)})
    monkeypatch.setattr(blocks, "COVERED_PACKAGE", "pkg")
    edges = generate.import_edges(generate.read_blocks(tmp_path), tmp_path)
    assert edges == {("b.file_user", "a.file_impl"): {"Thing"}}


def test_a_new_file_on_no_block_is_refused(tmp_path, monkeypatch):
    _write(tmp_path, "pkg/a/one.py", "")
    _write(tmp_path, "pkg/new/two.py", "")
    monkeypatch.setattr(blocks, "BLOCKS", {"a": ("pkg/a",)})
    monkeypatch.setattr(blocks, "COVERED_PACKAGE", "pkg")
    with pytest.raises(ValueError, match="pkg/new/two.py"):
        blocks.block_files(tmp_path)


def test_docstrings_cannot_break_out_of_a_string():
    assert generate.quoted("it's a \\ path") == "'it\\'s a \\\\ path'"


def test_the_repository_renders_with_every_arrow_landing_on_a_box():
    boxes = {fqn for files in generate.read_blocks().values() for node in files for fqn in node.boxes()}
    arrows = re.findall(r"^  (\S+) -\[\w+\]-> (\S+)", generate.render(), re.M)
    assert arrows and {end for arrow in arrows for end in arrow} <= boxes


def test_a_hand_written_pointer_to_renamed_code_is_refused(tmp_path):
    _write(tmp_path, "stages.c4", "closing.stage_x -[code]-> closing.file_target_closing.item_NoSuchClass")
    with pytest.raises(ValueError, match="item_NoSuchClass"):
        generate.check_pointers(generate.read_blocks(), tmp_path)


@pytest.mark.parametrize("view", ["closing_ascent", "closing_ours"])
def test_playing_a_closing_visits_every_arrow_between_its_stages(view):
    text = (generate.MODEL_DIR / "closings.c4").read_text(encoding="utf-8")
    model, views = text.split("\nviews {")
    played = views.split("dynamic view %s {" % view)[1].split("\n  }\n")[0]
    arrow = r"^\s+((?:%s)\.stage_\w+ -\[then\]-> .+)$" % ("ascent" if view == "closing_ascent" else "closing")
    steps = re.findall(arrow, played, re.M)
    assert steps and sorted(steps) == sorted(re.findall(arrow, model, re.M))


def test_a_file_pattern_that_matches_nothing_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="pigeon"):
        blocks.python_files("pkg/pigeon_*.py", tmp_path)
