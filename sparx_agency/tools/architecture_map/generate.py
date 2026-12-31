"""Fills the ZSON map with what is inside each block: files, classes, functions, and who uses whom.

Reads the code named in ``blocks.py`` and writes ``model/generated.c4``. Run it
again after the code changes; ``run.sh`` does so on every start. Standard
library only; the code is parsed, never imported.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

from sparx_agency.tools.architecture_map.blocks import BLOCKS, REPO_ROOT, block_files
from sparx_agency.tools.architecture_map.outline import Item, Outline, read_outline

MODEL_DIR = Path(__file__).resolve().parent / "model"
OUTPUT = MODEL_DIR / "generated.c4"
_SUMMARY_CHARS = 160
#: Blocks that also hold hand-written boxes (the stages of a closing, or the networks): drawn without their neighbours.
_PARTLY_BY_HAND = ("ascent", "ascent_models", "closing")
#: The one whose own click opens a hand-written view. A playable view cannot be that: versions.c4 links to the closings.
_OPENED_BY_HAND = ("ascent_models",)
#: A block with more files than this is drawn without its neighbours: the arrows to them bury its own.
_FILES_WITH_NEIGHBOURS = 10


def quoted(text: str) -> str:
    """A LikeC4 string."""
    return "'%s'" % text.replace("\\", "\\\\").replace("'", "\\'")


def summary(doc: str) -> str:
    """The first sentence of a docstring, as plain text that fits in a box."""
    first = re.sub(r"\s+", " ", doc.strip().split("\n\n")[0])
    first = re.sub(r":\w+:`~?\.*([^`]+)`", r"\1", first).replace("`", "")
    first = re.split(r"(?<=[.?!]) (?=[A-Z])", first)[0]
    return first if len(first) <= _SUMMARY_CHARS else first[:_SUMMARY_CHARS].rsplit(" ", 1)[0] + "…"


class FileNode:
    """One file's place on the map."""

    def __init__(self, block: str, path: Path, outline: Outline, title: str):
        self.path, self.outline, self.title = path, outline, title
        self.id = "file_" + re.sub(r"\W", "_", title[:-len(".py")])
        self.fqn = "%s.%s" % (block, self.id)

    def item_fqn(self, item_path: Iterable[str]) -> str:
        """The map id of a class or function in this file."""
        return ".".join([self.fqn] + ["item_" + name for name in item_path])

    def boxes(self) -> List[str]:
        """The map ids of this file and everything in it."""
        items = self.outline.items
        return [self.fqn, *(self.item_fqn((i.name,)) for i in items),
                *(self.item_fqn((i.name, child.name)) for i in items for child in i.children)]


def block_titles() -> Dict[str, str]:
    """Block id -> title, from the hand-written ``zson.c4``.

    Raises:
        ValueError: ``zson.c4`` and ``blocks.py`` do not name the same blocks.
    """
    titles = dict(re.findall(r"^  (\w+) = block '([^']+)'", (MODEL_DIR / "zson.c4").read_text(encoding="utf-8"), re.M))
    if set(titles) != set(BLOCKS):
        raise ValueError("zson.c4 and blocks.py disagree on these blocks: %s" % sorted(set(titles) ^ set(BLOCKS)))
    return titles


def check_pointers(blocks: Dict[str, List["FileNode"]], model_dir: Path = MODEL_DIR) -> None:
    """Every file, class and function the hand-written model points at must still exist.

    Raises:
        ValueError: The code moved or was renamed, and the hand-written part was not updated.
    """
    known = {fqn for files in blocks.values() for node in files for fqn in node.boxes()}
    for source in sorted(model_dir.glob("*.c4")):
        if source.name != OUTPUT.name:
            named = set(re.findall(r"\b\w+\.file_\w+(?:\.item_\w+)*", source.read_text(encoding="utf-8")))
            if named - known:
                raise ValueError("%s points at code that is gone: %s" % (source.name, ", ".join(sorted(named - known))))


def _titles(paths: List[Path]) -> Dict[Path, str]:
    """File names, with the folder in front where the name alone is ambiguous or says nothing."""
    names = [p.name for p in paths]
    return {p: p.name if names.count(p.name) == 1 and p.name != "__init__.py" else "%s/%s" % (p.parent.name, p.name)
            for p in paths}


def read_blocks(root: Path = REPO_ROOT) -> Dict[str, List[FileNode]]:
    """Every block's files, parsed. An ``__init__.py`` counts only when it defines something."""
    blocks = {}
    for block, paths in block_files(root).items():
        outlines = {p: read_outline(p, root) for p in paths}
        kept = [p for p in paths if p.name != "__init__.py" or outlines[p].items]
        titles = _titles(kept)
        blocks[block] = [FileNode(block, p, outlines[p], titles[p]) for p in kept]
    return blocks


def _resolver(blocks: Dict[str, List[FileNode]], root: Path):
    """Finds the file behind an imported name, looking through ``__init__.py`` re-exports."""
    nodes = {n.outline.module: n for files in blocks.values() for n in files}
    packages: Dict[str, Optional[Outline]] = {}

    def package(module: str) -> Optional[Outline]:
        if module not in packages:
            init = root.joinpath(*module.split("."), "__init__.py")
            packages[module] = read_outline(init, root) if init.is_file() else None
        return packages[module]

    def resolve(module: str, name: Optional[str], seen: Tuple[str, ...] = ()) -> Optional[FileNode]:
        if name and "%s.%s" % (module, name) in nodes:
            return nodes["%s.%s" % (module, name)]
        if module in seen:
            return None
        init = package(module)
        if init is not None and name:
            for source, exported in init.imports:
                if exported == name and source != module:
                    found = resolve(source, name, (*seen, module))
                    if found:
                        return found
        return nodes.get(module)

    return resolve


def import_edges(blocks: Dict[str, List[FileNode]], root: Path = REPO_ROOT) -> Dict[Tuple[str, str], Set[str]]:
    """``(importing file, imported file)`` -> the names imported."""
    resolve = _resolver(blocks, root)
    edges: Dict[Tuple[str, str], Set[str]] = {}
    for node in (n for files in blocks.values() for n in files):
        for module, name in node.outline.imports:
            target = resolve(module, name)
            if target is not None and target is not node:
                edges.setdefault((node.fqn, target.fqn), set()).add(name or target.title)
    return edges


def _call_edges(node: FileNode) -> List[Tuple[str, str]]:
    paths = [((item.name,), item) for item in node.outline.items]
    paths += [((item.name, child.name), child) for item in node.outline.items for child in item.children]
    return [(node.item_fqn(path), node.item_fqn(used)) for path, item in paths for used in sorted(item.uses)
            if used != path[:len(used)] and path != used[:len(path)]]  # a box has no arrow to what contains it


def _properties(doc: str, lines: int, path: Path, line: int, pad: str) -> List[str]:
    out = [pad + "technology '%d lines'" % lines]
    if doc.strip():
        out += [pad + "summary " + quoted(summary(doc)), pad + "description " + quoted(doc.strip())]
    return out + [pad + "link vscode://file%s:%d 'Open in VS Code'" % (str(path).replace(" ", "%20"), line)]


def _item_lines(item: Item, node: FileNode, pad: str) -> List[str]:
    title = item.name if item.kind == "class" else item.name + "()"
    out = ["%sitem_%s = %s %s {" % (pad, item.name, item.kind, quoted(title))]
    out += _properties(item.doc, item.lines, node.path, item.line, pad + "  ")
    for child in item.children:
        out += _item_lines(child, node, pad + "  ")
    return out + [pad + "}"]


def _model(blocks: Dict[str, List[FileNode]], root: Path) -> List[str]:
    out = ["model {"]
    for block, files in blocks.items():
        out.append("  extend %s {" % block)
        for node in files:
            out.append("    %s = file %s {" % (node.id, quoted(node.title)))
            out += _properties(node.outline.doc, node.outline.lines, node.path, 1, "      ")
            for item in node.outline.items:
                out += _item_lines(item, node, "      ")
            out.append("    }")
        out.append("  }")
    for (source, target), names in sorted(import_edges(blocks, root).items()):
        shown = sorted(names)[:3] + (["…"] if len(names) > 3 else [])
        out.append("  %s -[imports]-> %s %s" % (source, target, quoted(", ".join(shown))))
    for node in (n for files in blocks.values() for n in files):
        out += ["  %s -[calls]-> %s" % edge for edge in _call_edges(node)]
    return out + ["}"]


def _view(fqn: str, title: Iterable[str], includes: Iterable[str]) -> List[str]:
    path = " / ".join(part.replace("/", "\\/") for part in title)
    scope = "" if fqn in _OPENED_BY_HAND else " of " + fqn
    return ["  view view_%s%s {" % (fqn.replace(".", "_"), scope), "    title " + quoted(path)] + [
        "    include " + i for i in includes] + [
        "    exclude * where kind is stage or kind is files", "    exclude * -> * where kind is flow", "    autoLayout LeftRight 90 40", "  }"]


def _views(blocks: Dict[str, List[FileNode]]) -> List[str]:
    """One view per block, file and class, so that every box with contents opens on a click."""
    out, titles = ["views {"], block_titles()
    for block, files in blocks.items():
        folder = ("Blocks", titles[block])
        crowded = len(files) > _FILES_WITH_NEIGHBOURS
        out += _view(block, folder, ("%s, %s.*" % (block, block) if crowded or block in _PARTLY_BY_HAND else "*",))
        for node in files:
            items = node.outline.items
            if not items:
                continue
            includes = ["%s, %s.*" % (node.fqn, node.fqn)]
            if len(items) == 1 and items[0].children:  # nothing to choose from: show the only class opened
                includes.append(node.item_fqn((items[0].name,)) + ".*")
            out += _view(node.fqn, (*folder, node.title), includes)
            for item in (i for i in items if i.children):
                fqn = node.item_fqn((item.name,))
                out += _view(fqn, (*folder, node.title, item.name), ["%s, %s.*" % (fqn, fqn)])
    return out + ["}"]


def render(root: Path = REPO_ROOT) -> str:
    """The generated half of the model, as LikeC4 source."""
    blocks = read_blocks(root)
    check_pointers(blocks)
    return "\n".join(["// Generated by generate.py from the code. Do not edit; edit zson.c4 instead."]
                     + _model(blocks, root) + _views(blocks)) + "\n"


def main() -> None:
    """Write the file, only when it changed: an open viewer reloads on every write."""
    text = render()
    if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != text:
        OUTPUT.write_text(text, encoding="utf-8")
    print("map updated: %s" % OUTPUT)


if __name__ == "__main__":
    main()
