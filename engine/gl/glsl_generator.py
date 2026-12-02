#!/usr/bin/env python3
"""
ASCEND V9 - GLSL Generator (Direct Mapping from SSA IR)

Converts SSA IR to GLSL shader code.
Direct mapping, no string hacks, deterministic output.
"""

from __future__ import annotations

from typing import ClassVar

from engine.ir.ssa import IRBlock, IRInstruction


class GLSLGenerator:
    """Generate GLSL code from SSA IR.

    Direct mapping from IR instructions to GLSL statements.
    Deterministic output: same IR always produces same GLSL.
    """

    # Arithmetic operation to GLSL mapping.  Comparisons, logic, shifts and
    # function-style ops are handled explicitly in _emit_instruction because
    # GLSL has no bool->float implicit conversion and no infix mod/pow.
    OP_MAP: ClassVar[dict[str, str]] = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "div": "/",
    }

    # Function name mapping
    FUNC_MAP: ClassVar[dict[str, str]] = {
        "sin": "sin",
        "cos": "cos",
        "tan": "tan",
        "asin": "asin",
        "acos": "acos",
        "atan": "atan",
        "atan2": "atan",
        "sqrt": "sqrt",
        "abs": "abs",
        "exp": "exp",
        "log": "log",
        "log10": "log10",
        "floor": "floor",
        "ceil": "ceil",
        "round": "round",
        "min": "min",
        "max": "max",
        "clamp": "clamp",
        "mix": "mix",
        "step": "step",
        "smoothstep": "smoothstep",
        "md_if": "md_if",
        "md_above": "md_above",
        "md_below": "md_below",
        "md_equal": "md_equal",
        "md_sqr": "sqr",
        "md_sign": "sign",
        "md_min": "min",
        "md_max": "max",
        "md_band": "band",
        "md_bor": "bor",
        "md_bnot": "bnot",
        "md_pow": "pow",
        "if": "md_if",
        "above": "md_above",
        "below": "md_below",
        "equal": "md_equal",
        "sqr": "sqr",
        "sign": "sign",
        "rand": "md_rand",
    }

    def __init__(self):
        self.uniforms: set[str] = set()
        self.inputs: set[str] = set()

    def generate(self, block: IRBlock, version: str = "330 core") -> str:
        """Generate complete GLSL shader from IR block.

        Args:
            block: SSA IR block
            version: GLSL version string

        Returns:
            Complete GLSL shader source code
        """
        # Generators are reused across compilations; reset per-shader state
        # so uniforms/inputs don't leak from the previous IR block.
        self.uniforms = set()
        self.inputs = set()

        lines = [f"#version {version}\n"]

        # Add common uniforms
        lines.append("uniform float u_time;")
        lines.append("uniform vec2 u_resolution;")
        lines.append("uniform sampler2D u_texture;")
        lines.append("in vec2 v_texcoord;")
        lines.append("out vec4 frag_color;\n")

        # Free variables (SSA names used but never defined in the block)
        # are program inputs — declare them as uniforms so the shader
        # actually compiles.  Literals and builtins are excluded.
        defined = {instr.out for instr in block.instructions}
        reserved = {"u_time", "u_resolution", "u_texture", "v_texcoord"}
        free_inputs: set[str] = set()
        for instr in block.instructions:
            for arg in instr.args:
                if not isinstance(arg, str) or arg in defined or arg in reserved:
                    continue
                try:
                    float(arg)
                    continue
                except (TypeError, ValueError):
                    pass
                if arg.isidentifier():
                    free_inputs.add(arg)

        # Add custom uniforms
        for uniform in sorted(self.uniforms | free_inputs):
            lines.append(f"uniform float {uniform};")

        if self.uniforms:
            lines.append("")

        # Generate function definitions
        lines.extend(self._generate_functions())

        # Generate main function
        lines.append("void main() {")
        lines.extend(self._generate_body(block))
        lines.append("}")

        return "\n".join(lines)

    def _generate_functions(self) -> list[str]:
        """Generate MilkDrop-specific GLSL functions."""
        return [
            "// MilkDrop functions",
            "float md_if(float cond, float a, float b) {",
            "    return cond > 0.0 ? a : b;",
            "}",
            "float md_above(float a, float b) {",
            "    return a > b ? 1.0 : 0.0;",
            "}",
            "float md_below(float a, float b) {",
            "    return a < b ? 1.0 : 0.0;",
            "}",
            "float md_equal(float a, float b) {",
            "    return abs(a - b) < 0.001 ? 1.0 : 0.0;",
            "}",
            "float sqr(float x) {",
            "    return x * x;",
            "}",
            "float sign(float x) {",
            "    return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);",
            "}",
            "float band(float a, float b) {",
            "    return float(int(a) & int(b));",
            "}",
            "float bor(float a, float b) {",
            "    return float(int(a) | int(b));",
            "}",
            "float bnot(float x) {",
            "    return float(~int(x));",
            "}",
            "float md_rand() {",
            "    return fract(sin(dot(v_texcoord, vec2(12.9898, 78.233))) * 43758.5453);",
            "}",
            "",
        ]

    def _generate_body(self, block: IRBlock) -> list[str]:
        """Generate main function body from IR block."""
        lines = []

        result_var = None
        for instr in block.instructions:
            line = self._emit_instruction(instr)
            if line:
                lines.append(f"    {line}")
            if instr.op == "assign" and instr.out.startswith("_result"):
                result_var = instr.out

        # Generate final color output from the lowered result variable;
        # fall back to white when the block has no result assignment.
        if result_var is not None:
            lines.append(f"    frag_color = vec4({result_var});")
        else:
            lines.append("    frag_color = vec4(1.0);")

        return lines

    def _emit_instruction(self, instr: IRInstruction) -> str:
        """Emit single instruction as GLSL statement."""
        op = instr.op
        out = instr.out
        args = instr.args

        # Constant
        if op == "const":
            return f"float {out} = {args[0]};"

        # Assignment
        if op == "assign":
            return f"float {out} = {args[0]};"

        # Unary operations
        if op == "neg":
            return f"float {out} = -{args[0]};"
        if op == "not":
            return f"float {out} = {args[0]} > 0.0 ? 0.0 : 1.0;"

        # Bitwise/shift operations need int casts — GLSL has no float <<
        if op in {"bitor", "bitand", "bitxor", "shl", "shr", "xor"}:
            sym = {
                "bitor": "|",
                "bitand": "&",
                "bitxor": "^",
                "shl": "<<",
                "shr": ">>",
                "xor": "^",
            }[op]
            return f"float {out} = float(int({args[0]}) {sym} int({args[1]}));"

        # Comparisons produce bool in GLSL; wrap in float() for the
        # float-typed SSA value.
        if op in {"eq", "neq", "lt", "lte", "gt", "gte"}:
            sym = {
                "eq": "==",
                "neq": "!=",
                "lt": "<",
                "lte": "<=",
                "gt": ">",
                "gte": ">=",
            }[op]
            return f"float {out} = float({args[0]} {sym} {args[1]});"

        # Logic ops: operands are floats; compare > 0 like the CPU executor.
        if op in {"and", "or"}:
            glsl_op = "&&" if op == "and" else "||"
            return (
                f"float {out} = float(({args[0]} > 0.0) {glsl_op} "
                f"({args[1]} > 0.0));"
            )

        # Function-style binary ops
        if op == "pow":
            return f"float {out} = pow({args[0]}, {args[1]});"
        if op == "mod":
            return f"float {out} = mod({args[0]}, {args[1]});"
        if op == "div_floor":
            return f"float {out} = floor({args[0]} / {args[1]});"
        if op == "div":
            # Allow inf/nan like MilkDrop/GLSL
            return f"float {out} = {args[0]} / {args[1]};"

        # Arithmetic binary operations
        if op in self.OP_MAP:
            return f"float {out} = {args[0]} {self.OP_MAP[op]} {args[1]};"

        # Function calls
        if op.startswith("call:"):
            func = op.split(":")[1]
            glsl_func = self.FUNC_MAP.get(func, func)
            args_str = ", ".join(args)
            return f"float {out} = {glsl_func}({args_str});"

        # Unknown operation
        return f"float {out} = 0.0;"

    def generate_fragment_only(self, block: IRBlock) -> str:
        """Generate only fragment shader body (for hot-reload)."""
        lines = self._generate_body(block)
        return "\n".join(lines)


def ir_to_glsl(block: IRBlock, version: str = "330 core") -> str:
    """Convert SSA IR to GLSL shader.

    Main entry point for IR → GLSL conversion.
    """
    generator = GLSLGenerator()
    return generator.generate(block, version)
