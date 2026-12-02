#!/usr/bin/env python3
"""
ASCEND V9 - CPU JIT Fallback

Compiles SSA IR to callable Python functions via AST compilation.

Security model: every identifier and operand interpolated into the
generated source is validated — output names and variable operands must
match ``[A-Za-z_][A-Za-z0-9_]*``, constants must parse as floats, and
``call:`` targets must be present in ``SAFE_GLOBALS`` (or be the
built-in ``if`` selector).  Execution uses ``SAFE_GLOBALS`` with empty
``__builtins__``.  Arbitrary IR therefore cannot inject Python source.
"""

from __future__ import annotations

import ast
import math
import random
import re
from collections.abc import Callable
from typing import Any

from engine.ir.ssa import IRBlock, IRInstruction, hash_ir

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Safe globals for CPU execution
SAFE_GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    # Type casts used by bitwise-op lowering
    "float": float,
    "int": int,
    # Math functions
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sqrt": math.sqrt,
    "abs": abs,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    # MilkDrop functions
    "md_if": lambda c, a, b: a if c > 0 else b,
    "md_above": lambda a, b: 1.0 if a > b else 0.0,
    "md_below": lambda a, b: 1.0 if a < b else 0.0,
    "md_equal": lambda a, b: 1.0 if abs(a - b) < 0.001 else 0.0,
    "md_sqr": lambda x: x * x,
    "md_sign": lambda x: 1.0 if x > 0 else (-1.0 if x < 0 else 0.0),
    "md_rand": random.random,
    "md_band": lambda a, b: float(int(a) & int(b)),
    "md_bor": lambda a, b: float(int(a) | int(b)),
    "md_bnot": lambda x: float(~int(x)),
    "md_min": min,
    "md_max": max,
    "md_pow": pow,
    "band": lambda a, b: float(int(a) & int(b)),
    "bor": lambda a, b: float(int(a) | int(b)),
    "bnot": lambda x: float(~int(x)),
    # Additional MilkDrop/GLSL functions reachable via lowering
    "rand": random.random,
    "mod": lambda a, b: a - b * math.floor(a / b) if b != 0 else float("nan"),
    "clamp": lambda x, lo, hi: min(max(x, lo), hi),
    "mix": lambda a, b, t: a + (b - a) * t,
    "step": lambda edge, x: 0.0 if x < edge else 1.0,
    "smoothstep": lambda e0, e1, x: (
        (lambda t: t * t * (3.0 - 2.0 * t))(
            min(max((x - e0) / (e1 - e0), 0.0), 1.0) if e1 != e0 else 0.0
        )
    ),
}


class CPUJITExecutor:
    """CPU JIT executor for SSA IR.

    Compiles IR to callable Python functions using AST compilation.
    Generated source is restricted to validated identifiers, numeric
    literals, and ``SAFE_GLOBALS`` call targets; ``__builtins__`` is
    empty, so IR cannot escape the sandbox.
    """

    def __init__(self):
        """Initialize CPU JIT executor."""
        self.cache: dict[str, Callable] = {}  # IR hash → callable

    def compile_to_callable(self, block: IRBlock) -> Callable[[dict[str, float]], float]:
        """Compile IR block to callable Python function.

        Args:
            block: SSA IR block

        Returns:
            Callable that takes vars dict and returns result
        """
        # Generate Python code from IR
        code_lines = self._ir_to_python(block)
        code = "\n".join(code_lines)

        # Build Python AST from code
        tree = ast.parse(code, mode="exec")

        # Compile AST to code object
        code_obj = compile(tree, "<string>", "exec")

        # Create execution context
        exec_globals = SAFE_GLOBALS.copy()
        exec_locals = {}

        # Execute to define the function
        exec(code_obj, exec_globals, exec_locals)

        # Return the generated function
        return exec_locals.get("_execute", lambda vars: 0.0)

    @staticmethod
    def _check_ident(name: str, what: str = "identifier") -> str:
        """Return *name* if it is a safe Python identifier, else raise."""
        if not isinstance(name, str) or not _IDENT_RE.fullmatch(name):
            raise ValueError(f"Unsafe {what} in IR: {name!r}")
        return name

    @staticmethod
    def _operand(arg) -> str:
        """Validate an IR operand for codegen.

        Accepts SSA variable names or numeric literals; returns a string
        safe to embed in generated Python source.
        """
        if isinstance(arg, str) and _IDENT_RE.fullmatch(arg):
            return arg
        try:
            return repr(float(arg))
        except (TypeError, ValueError):
            raise ValueError(f"Unsafe operand in IR: {arg!r}") from None

    def _ir_to_python(self, block: IRBlock) -> list[str]:
        """Convert IR block to Python code.

        Args:
            block: SSA IR block

        Returns:
            List of Python code lines
        """
        lines = [
            "def _execute(vars):",
            "    result = 0.0",
        ]

        # Bind user variables: SSA names look like ``{var}_{n}``; anything
        # referenced but never defined is a program input read from vars.
        defined = {instr.out for instr in block.instructions}
        defined.add("result")
        used: set[str] = set()
        for instr in block.instructions:
            for arg in instr.args:
                if isinstance(arg, str) and _IDENT_RE.fullmatch(arg):
                    used.add(arg)
        for name in sorted(used - defined):
            self._check_ident(name)
            src = name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit() else name
            lines.append(f"    {name} = vars.get({src!r}, vars.get({name!r}, 0.0))")

        result_var = None
        for instr in reversed(block.instructions):
            if instr.op == "assign" and instr.out.startswith("_result"):
                result_var = instr.out
                break

        for instr in block.instructions:
            line = self._emit_instruction(instr)
            lines.append(f"    {line}")

        if result_var is not None:
            lines.append(f"    result = {result_var}")
        lines.append("    return result")
        return lines

    def _emit_instruction(self, instr: IRInstruction) -> str:
        """Emit single instruction as Python code.

        Args:
            instr: IR instruction

        Returns:
            Python code line
        """
        op = instr.op
        out = self._check_ident(instr.out, "output name")
        args = instr.args
        operands = [self._operand(a) for a in args]

        # Constant
        if op == "const":
            return f"{out} = {operands[0]}"

        # Assignment — bind the SSA target so later reads of the variable
        # resolve (previously only the implicit ``result`` was written).
        if op == "assign":
            return f"{out} = {operands[0]}"

        # Binary operations
        if op == "add":
            return f"{out} = {operands[0]} + {operands[1]}"
        if op == "sub":
            return f"{out} = {operands[0]} - {operands[1]}"
        if op == "mul":
            return f"{out} = {operands[0]} * {operands[1]}"
        if op == "div":
            # Raw division like GLSL (inf/nan on /0), guarded because
            # Python raises ZeroDivisionError on float division by zero.
            return (
                f"{out} = ({operands[0]} / {operands[1]}) "
                f"if {operands[1]} != 0 else float('nan')"
            )
        if op == "pow":
            return f"{out} = {operands[0]} ** {operands[1]}"
        if op == "mod":
            return (
                f"{out} = ({operands[0]} % {operands[1]}) "
                f"if {operands[1]} != 0 else float('nan')"
            )

        # Unary operations
        if op == "neg":
            return f"{out} = -{operands[0]}"
        if op == "not":
            return f"{out} = 0.0 if {operands[0]} > 0 else 1.0"

        # Comparisons
        if op == "eq":
            return f"{out} = 1.0 if {operands[0]} == {operands[1]} else 0.0"
        if op == "neq":
            return f"{out} = 1.0 if {operands[0]} != {operands[1]} else 0.0"
        if op == "lt":
            return f"{out} = 1.0 if {operands[0]} < {operands[1]} else 0.0"
        if op == "lte":
            return f"{out} = 1.0 if {operands[0]} <= {operands[1]} else 0.0"
        if op == "gt":
            return f"{out} = 1.0 if {operands[0]} > {operands[1]} else 0.0"
        if op == "gte":
            return f"{out} = 1.0 if {operands[0]} >= {operands[1]} else 0.0"

        # Bitwise operations (MilkDrop int-cast semantics, like band/bor)
        if op == "bitor":
            return f"{out} = float(int({operands[0]}) | int({operands[1]}))"
        if op == "bitand":
            return f"{out} = float(int({operands[0]}) & int({operands[1]}))"
        if op == "bitxor":
            return f"{out} = float(int({operands[0]}) ^ int({operands[1]}))"

        # Logic
        if op == "and":
            return f"{out} = 1.0 if ({operands[0]} > 0 and {operands[1]} > 0) else 0.0"
        if op == "or":
            return f"{out} = 1.0 if ({operands[0]} > 0 or {operands[1]} > 0) else 0.0"

        # Function calls — target must be a safe global or the "if"
        # selector emitted by visit_If (args: test, then, else).
        if op.startswith("call:"):
            func = op.split(":", 1)[1]
            if func == "if":
                if len(operands) != 3:
                    raise ValueError("call:if expects 3 operands")
                return f"{out} = {operands[1]} if {operands[0]} > 0 else {operands[2]}"
            self._check_ident(func, "call target")
            if func not in SAFE_GLOBALS:
                raise ValueError(f"Unsafe call target in IR: {func!r}")
            args_str = ", ".join(operands)
            return f"{out} = {func}({args_str})"

        # Unknown operation: emit a harmless constant rather than
        # interpolating unvalidated text.
        return f"{out} = 0.0"

    def execute(self, block: IRBlock, vars: dict[str, float]) -> float:
        """Execute IR block on CPU.

        Args:
            block: SSA IR block
            vars: Variable values

        Returns:
            Result value; NaN when evaluation hits a domain error
            (matching the GPU path's inf/nan behaviour instead of
            propagating math exceptions).
        """
        key = hash_ir(block)
        func = self.cache.get(key)
        if func is None:
            func = self.compile_to_callable(block)
            if len(self.cache) >= 1024:
                self.cache.clear()
            self.cache[key] = func
        try:
            return func(vars)
        except (ArithmeticError, ValueError, OverflowError):
            return float("nan")
