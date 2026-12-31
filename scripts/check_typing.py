import ast
import io
import re
import subprocess
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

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


def sources() -> Iterator[Path]:
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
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


def policy(source: str) -> Iterator[tuple[int, str]]:
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and re.search(
            r"#\s*(?:type\s*:\s*ignore|(?:based)?pyright\s*:|mypy\s*:)", token.string, re.I
        ):
            yield token.start[0], "type suppression"

    tree = ast.parse(source, type_comments=True)
    aliases: dict[str, str] = {}
    methods: set[ast.stmt] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            methods.update(node.body)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name

    def name(expr: ast.expr) -> str:
        if isinstance(expr, ast.Name):
            return aliases.get(expr.id, expr.id)
        if isinstance(expr, ast.Attribute):
            module = name(expr.value)
            if module == "collections" and expr.attr == "abc":
                return "collections.abc"
            if module in {
                "typing",
                "typing_extensions",
                "builtins",
                "collections",
                "collections.abc",
            }:
                return expr.attr
        return ""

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
    failed = False
    for path in paths:
        with tokenize.open(path) as stream:
            for line, message in policy(stream.read()):
                print(f"{path}:{line}: {message}", flush=True)
                failed = True
    result = subprocess.run(
        ["pyright", "--pythonpath", sys.executable, "--warnings", "--stats", *paths]
    )
    return result.returncode or int(failed)


if __name__ == "__main__":
    sys.exit(main())
