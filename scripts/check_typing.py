import ast
import io
import re
import subprocess
import sys
import tokenize
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import TypeGuard

CONTAINERS = {
    "list",
    "set",
    "dict",
    "tuple",
    "frozenset",
    "type",
    "deque",
    "defaultdict",
    "ordereddict",
    "counter",
    "chainmap",
    "mapping",
    "mutablemapping",
    "sequence",
    "mutablesequence",
    "mutableset",
    "iterable",
    "iterator",
    "asynciterable",
    "asynciterator",
    "callable",
    "collection",
    "generator",
    "asyncgenerator",
}


def is_array(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def sources() -> Iterator[Path]:
    with Path("pyproject.toml").open("rb") as stream:
        include: object = tomllib.load(stream)["tool"]["pyright"]["include"]
    if not is_array(include) or not include:
        raise ValueError("Expected nonempty Pyright include list")
    roots: list[str] = []
    for root in include:
        if not isinstance(root, str) or not root:
            raise ValueError("Expected a Pyright include path")
        roots.append(root)
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *roots]
    )
    for name in names.decode().split("\0"):
        path = Path(name)
        if not path.is_file():
            continue
        if path.suffix in {".py", ".pyi", ".pyw"}:
            yield path
        else:
            with path.open("rb") as stream:
                if re.match(rb"#!.*\bpython[0-9.]*\b", stream.readline(256)):
                    yield path


def module_name(path: Path) -> str:
    return (
        path.with_suffix("")
        .as_posix()
        .removeprefix("src/")
        .replace("/", ".")
        .removesuffix(".__init__")
    )


class Aliases:
    def __init__(self, trees: dict[Path, ast.Module]) -> None:
        self.bindings: dict[str, str] = {}
        for path, tree in trees.items():
            module = module_name(path)
            package = module if path.stem == "__init__" else module.rpartition(".")[0]
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for item in node.names:
                        local = item.asname or item.name.split(".")[0]
                        self.bindings[f"{module}.{local}"] = item.name if item.asname else local
                elif isinstance(node, ast.ImportFrom):
                    prefix = node.module or ""
                    if node.level:
                        parents = package.split(".")[: len(package.split(".")) + 1 - node.level]
                        prefix = ".".join([*parents, prefix]).rstrip(".")
                    for item in node.names:
                        self.bindings[f"{module}.{item.asname or item.name}"] = (
                            f"{prefix}.{item.name}"
                        )
                elif isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(
                    node.value, ast.Name | ast.Attribute
                ):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name):
                            self.bindings[f"{module}.{target.id}"] = self.resolve(
                                module, node.value
                            )

    def resolve(self, module: str, expr: ast.expr) -> str:
        if isinstance(expr, ast.Name):
            key = f"{module}.{expr.id}"
        elif isinstance(expr, ast.Attribute):
            key = f"{self.resolve(module, expr.value)}.{expr.attr}"
        else:
            return ""
        seen: set[str] = set()
        while key in self.bindings and key not in seen:
            seen.add(key)
            key = self.bindings[key]
        return key


def policy(
    path: Path, source: str, tree: ast.Module, aliases: Aliases
) -> Iterator[tuple[int, str]]:
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and re.search(
            r"#\s*(?:type\s*:\s*ignore|(?:based)?pyright\s*:|mypy\s*:)", token.string, re.I
        ):
            yield token.start[0], "type suppression"

    module = module_name(path)
    methods = {stmt for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef) for stmt in cls.body}

    def name(expr: ast.expr) -> str:
        key = aliases.resolve(module, expr)
        if key == "_typeshed.Incomplete":
            return "Any"
        owner, _, member = key.rpartition(".")
        if member in {"Any", "cast"} and owner not in {"typing", "typing_extensions"}:
            return ""
        if member.lower() in CONTAINERS and owner not in {
            "typing",
            "typing_extensions",
            "collections",
            "collections.abc",
            "builtins",
            module,
        }:
            return ""
        return member

    def annotation(expr: ast.expr) -> Iterator[str]:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            try:
                quoted = ast.parse(expr.value, mode="eval").body
            except SyntaxError:
                return
            yield from annotation(quoted)
        elif isinstance(expr, ast.Subscript):
            if name(expr.value) == "Literal":
                return
            if name(expr.value) == "Annotated" and isinstance(expr.slice, ast.Tuple):
                yield from annotation(expr.slice.elts[0])
            else:
                yield from annotation(expr.slice)
        elif name(expr) == "Any":
            yield "explicit Any"
        elif name(expr).lower() in CONTAINERS:
            yield f"bare {name(expr)}"
        elif isinstance(expr, ast.Tuple | ast.List | ast.BinOp | ast.Starred):
            for child in ast.iter_child_nodes(expr):
                if isinstance(child, ast.expr):
                    yield from annotation(child)

    def type_arguments(node: ast.AST) -> Iterator[ast.expr]:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if node.returns:
                yield node.returns
            if node.type_comment:
                signature = ast.parse(node.type_comment, mode="func_type")
                yield from signature.argtypes
                yield signature.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation
            if name(node.annotation) == "TypeAlias" and node.value:
                yield node.value
        elif isinstance(node, ast.arg) and node.annotation:
            yield node.annotation
        elif isinstance(
            node, ast.arg | ast.Assign | ast.For | ast.AsyncFor | ast.With | ast.AsyncWith
        ):
            if node.type_comment:
                yield ast.parse(node.type_comment, mode="eval").body
        elif isinstance(node, ast.ClassDef):
            yield from node.bases
        elif isinstance(node, ast.Subscript):
            generic = name(node.value)
            if generic.lower() in CONTAINERS or (generic[:1].isupper() and not generic.isupper()):
                yield node
        elif isinstance(node, ast.Call):
            factory = name(node.func)
            if factory in {"ForwardRef", "cast"}:
                yield from node.args[:1]
            elif factory in {"TypeVar", "TypeVarTuple", "ParamSpec", "NewType", "TypeAliasType"}:
                yield from node.args[1:]
                yield from (
                    kw.value
                    for kw in node.keywords
                    if kw.arg in {"bound", "default", "value", "tp"}
                )
            elif factory in {"TypedDict", "NamedTuple"} and len(node.args) == 1:
                yield from (kw.value for kw in node.keywords)
            elif (
                factory == "TypedDict" and len(node.args) > 1 and isinstance(node.args[1], ast.Dict)
            ):
                yield from node.args[1].values
            elif (
                factory == "NamedTuple"
                and len(node.args) > 1
                and isinstance(node.args[1], ast.List | ast.Tuple)
            ):
                for field in node.args[1].elts:
                    if isinstance(field, ast.Tuple | ast.List):
                        yield from field.elts[1:2]

    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}

    def declared_type(node: ast.Return | ast.AnnAssign) -> ast.expr | None:
        if isinstance(node, ast.AnnAssign):
            return node.annotation
        parent = parents[node]
        while not isinstance(parent, ast.FunctionDef | ast.AsyncFunctionDef):
            parent = parents[parent]
        return parent.returns

    findings: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt | ast.expr | ast.arg):
            continue
        for expr in type_arguments(node):
            findings.update((node.lineno, msg) for msg in annotation(expr))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            args = node.args
            positional = args.posonlyargs + args.args
            if node in methods and not any(name(d) == "staticmethod" for d in node.decorator_list):
                positional = positional[1:]
            for arg in [*positional, *args.kwonlyargs, args.vararg, args.kwarg]:
                if arg and arg.annotation is None:
                    yield arg.lineno, f"missing type for {arg.arg}"
            if node.returns is None:
                yield node.lineno, "missing return type"
        elif isinstance(node, ast.Return | ast.AnnAssign) and isinstance(node.value, ast.Call):
            declared = declared_type(node)
            if declared is not None and name(declared) == "object":
                continue
            call = node.value
            if aliases.resolve(module, call.func) in {"json.load", "json.loads"} or (
                isinstance(call.func, ast.Name)
                and call.func.id == "getattr"
                and len(call.args) == 2
            ):
                yield node.lineno, "unvalidated value"
        elif (
            isinstance(node, ast.Name | ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and name(node) in {"Any", "cast", "no_type_check", "no_type_check_decorator"}
        ):
            findings.add((node.lineno, "explicit Any" if name(node) == "Any" else name(node)))
    yield from sorted(findings)


def main() -> int:
    paths = sorted(sources())
    if not paths:
        raise RuntimeError("No Python files found")
    files: dict[Path, str] = {}
    for path in paths:
        with tokenize.open(path) as stream:
            files[path] = stream.read()
    trees = {
        path: ast.parse(source, filename=str(path), type_comments=True)
        for path, source in files.items()
    }
    aliases = Aliases(trees)
    failed = False
    for path, source in files.items():
        for line, message in policy(path, source, trees[path], aliases):
            print(f"{path}:{line}: {message}", flush=True)
            failed = True
    result = subprocess.run(
        ["pyright", "--pythonpath", sys.executable, "--warnings", "--stats", *paths]
    )
    return result.returncode or int(failed)


if __name__ == "__main__":
    sys.exit(main())
