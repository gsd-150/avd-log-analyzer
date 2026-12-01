"""Parse decorator-only responses and attach the same contracts to each implementation."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from inspect import getsource, signature
from pathlib import Path
import re
import sys

from targets import TARGET_FUNCTIONS


PURE_BUILTINS = (
    "abs", "all", "any", "bool", "enumerate", "int", "isinstance", "len", "list",
    "max", "min", "range", "reversed", "set", "sorted", "sum", "tuple", "zip",
)
EXPRESSION_NODES = (
    ast.Name, ast.Constant, ast.Call, ast.keyword, ast.IfExp, ast.Compare, ast.BoolOp,
    ast.UnaryOp, ast.BinOp, ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Set,
    ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    ast.comprehension, ast.Load, ast.Store, ast.cmpop, ast.boolop, ast.unaryop,
    ast.Add, ast.Sub, ast.Mult, ast.Mod, ast.Div, ast.FloorDiv,
)
DOMAIN_REQUIRE = {
    "F1": "lambda window_sec: window_sec > 0",
    "F2": (
        "lambda timestamps, window_sec, threshold: window_sec > 0 and threshold > 0 "
        "and all(a <= b for a, b in zip(timestamps, timestamps[1:]))"
    ),
    "F3": (
        "lambda intervals: all(s <= e for s, e in intervals) "
        "and all(a <= b for a, b in zip(intervals, intervals[1:]))"
    ),
}


class InvalidContract(ValueError):
    """The model output cannot be evaluated in the allowed expression format."""


@dataclass(frozen=True)
class Contract:
    decorators: str
    pre_count: int
    post_count: int


def parse_contract(target_id: str, text: str) -> Contract:
    text = text.strip()
    fence = re.fullmatch(r"```(?:python|py)?\s*\n([\s\S]*?)\n```", text)
    if fence:
        text = fence[1]
    if len(text) > 12000:
        raise InvalidContract("decorator text exceeds 12000 characters")
    try:
        tree = ast.parse(f"{text}\ndef _candidate_placeholder():\n    pass\n")
    except SyntaxError as exc:
        raise InvalidContract(f"line {exc.lineno}: {exc.msg}") from exc

    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
            or tree.body[0].name != "_candidate_placeholder"):
        raise InvalidContract("expected only decorators on the supplied signature")
    decorators = tree.body[0].decorator_list
    params = set(signature(TARGET_FUNCTIONS[target_id]).parameters)
    counts = {"require": 0, "ensure": 0}

    for deco in decorators:
        if (not isinstance(deco, ast.Call) or not isinstance(deco.func, ast.Attribute)
                or not isinstance(deco.func.value, ast.Name) or deco.func.value.id != "icontract"
                or deco.func.attr not in counts or len(deco.args) != 1 or deco.keywords
                or not isinstance(deco.args[0], ast.Lambda)):
            raise InvalidContract("each decorator must be @icontract.require/ensure(lambda ...)")

        kind = deco.func.attr
        condition = deco.args[0]
        args = condition.args
        if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults:
            raise InvalidContract("use ordinary lambda parameters without defaults")
        available = params | {"result"} if kind == "ensure" else params
        if any(arg.arg not in available for arg in args.args):
            raise InvalidContract(f"unknown {kind} parameter")

        nodes = list(ast.walk(condition.body))
        local_names = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        if any(name.startswith("_") and name != "_" or name in PURE_BUILTINS for name in local_names):
            raise InvalidContract("unsupported comprehension variable")
        allowed_names = local_names | set(PURE_BUILTINS) | {arg.arg for arg in args.args}
        if len(nodes) > 500:
            raise InvalidContract("condition exceeds 500 expression nodes")
        for node in nodes:
            if not isinstance(node, EXPRESSION_NODES):
                raise InvalidContract(f"unsupported expression: {type(node).__name__}")
            if isinstance(node, ast.Name) and node.id not in allowed_names:
                raise InvalidContract(f"unknown expression name: {node.id}")
            if isinstance(node, ast.Call) and (
                not isinstance(node.func, ast.Name) or node.func.id not in PURE_BUILTINS
            ):
                raise InvalidContract("only listed pure builtins may be called")
            if isinstance(node, ast.Constant) and (
                type(node.value) not in (bool, int, type(None))
                or type(node.value) is int and abs(node.value) > 10**12
            ):
                raise InvalidContract("only booleans, bounded integer literals and None are allowed")
        counts[kind] += 1

    if not 1 <= counts["ensure"] <= 6 or counts["require"] > 4:
        raise InvalidContract("expected 1–6 postconditions and at most 4 preconditions")
    return Contract("\n".join(f"@{ast.unparse(deco)}" for deco in decorators),
                    counts["require"], counts["ensure"])


def attach_contract(path: Path, target_id: str, fn, contract: Contract):
    # The trusted domain is evaluated before model preconditions. It is excluded
    # from the model precondition acceptance measurement.
    header = "from __future__ import annotations\nimport icontract\n\n"
    domain = f"@icontract.require({DOMAIN_REQUIRE[target_id]})\n"
    path.write_text(f"{header}{contract.decorators}\n{domain}{getsource(fn)}", encoding="utf-8")
    spec = spec_from_file_location("p2_checked", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, fn.__name__)
