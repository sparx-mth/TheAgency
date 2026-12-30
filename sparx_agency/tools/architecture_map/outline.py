"""Reads the shape of a Python file without importing it: its classes, functions, calls and imports."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class Item:
    """A class, function or method.

    Attributes:
        name: Its name in the code.
        kind: ``"class"`` or ``"function"``.
        doc: Its docstring, or an empty string.
        line: The line of its ``def`` or ``class``, from 1.
        lines: Length in lines.
        children: A class's methods.
        uses: Paths of the items of the same file it calls, such as ``("Planner", "plan")``.
    """

    name: str
    kind: str
    doc: str
    line: int
    lines: int
    children: List["Item"] = field(default_factory=list)
    uses: Set[Tuple[str, ...]] = field(default_factory=set)


@dataclass
class Outline:
    """One file: its docstring, length, items, and every ``(module, name)`` it imports (name may be None)."""

    module: str
    doc: str
    lines: int
    items: List[Item]
    imports: Set[Tuple[str, Optional[str]]]


@dataclass
class _Scope:
    """The names one file defines, for resolving calls within it."""

    top: Set[str]
    methods: Dict[str, Set[str]]
    bases: Dict[str, List[str]]

    def owner(self, cls: str, method: str, seen: Sequence[str] = ()) -> Optional[str]:
        """The class of this file that defines ``method`` for ``cls``, following its base classes."""
        if cls in seen or cls not in self.methods:
            return None
        if method in self.methods[cls]:
            return cls
        owners = (self.owner(base, method, (*seen, cls)) for base in self.bases[cls])
        return next((o for o in owners if o), None)

    def uses(self, node: ast.AST, cls: Optional[str] = None) -> Set[Tuple[str, ...]]:
        """What the body of a function calls, or passes on, among this file's own items."""
        found: Set[Tuple[str, ...]] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) and child.id in self.top:
                found.add((child.id,))
            elif cls and isinstance(child, ast.Attribute):
                owner = self._attribute_owner(child, cls)
                if owner:
                    found.add((owner, child.attr))
        return found

    def _attribute_owner(self, node: ast.Attribute, cls: str) -> Optional[str]:
        value = node.value
        if isinstance(value, ast.Name) and value.id == "self":
            return self.owner(cls, node.attr)
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "super":
            return next((o for o in (self.owner(b, node.attr) for b in self.bases[cls]) if o), None)
        return None


def module_name(path: Path, root: Path) -> str:
    """The dotted import name of a file."""
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _functions(body: Sequence[ast.stmt]) -> List[ast.FunctionDef]:
    """The functions of a body, once each: a property's setter repeats its getter's name."""
    named: Dict[str, ast.FunctionDef] = {}
    for node in body:
        if isinstance(node, _FUNCTION) and not _is_dunder(node.name):
            named.setdefault(node.name, node)
    return list(named.values())


def _item(node: Union[ast.ClassDef, ast.FunctionDef]) -> Item:
    kind = "class" if isinstance(node, ast.ClassDef) else "function"
    return Item(node.name, kind, ast.get_docstring(node) or "", node.lineno, node.end_lineno - node.lineno + 1)


def _imports(tree: ast.Module, path: Path, module: str) -> Set[Tuple[str, Optional[str]]]:
    package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
    found: Set[Tuple[str, Optional[str]]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update((alias.name, None) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else []
            base = ".".join(base + ([node.module] if node.module else []))
            found.update((base, alias.name) for alias in node.names)
    return found


def read_outline(path: Path, root: Path) -> Outline:
    """Parse one file.

    Calls are found by name: a call to a function or class of the same file, and
    ``self.x`` or ``super().x`` where ``x`` is a method. Calls through other
    objects (``self.map.update()``) are not resolved.
    """
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    module = module_name(path, root)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    functions = _functions(tree.body)
    scope = _Scope(
        top={n.name for n in classes} | {n.name for n in functions},
        methods={n.name: {m.name for m in _functions(n.body)} for n in classes},
        bases={n.name: [b.id for b in n.bases if isinstance(b, ast.Name)] for n in classes})

    items = []
    for node in sorted([*classes, *functions], key=lambda n: n.lineno):
        item = _item(node)
        if isinstance(node, ast.ClassDef):
            item.uses = {(base,) for base in scope.bases[node.name] if base in scope.top}
            for child in _functions(node.body):
                method = _item(child)
                method.uses = scope.uses(child, node.name)
                item.children.append(method)
        else:
            item.uses = scope.uses(node)
        items.append(item)
    return Outline(module, ast.get_docstring(tree) or "", len(text.splitlines()), items, _imports(tree, path, module))
