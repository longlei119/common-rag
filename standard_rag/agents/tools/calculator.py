"""CalculatorTool：安全算术求值（仅数字与运算符，禁用名字与属性访问）。"""

from __future__ import annotations

import ast
import operator as op
from typing import Any

from standard_rag.agents.tools.base import Tool, ToolResult

# 支持的二元运算符
_BIN_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
}

# 支持的一元运算符
_UNARY_OPS = {
    ast.UAdd: op.pos,
    ast.USub: op.neg,
}


class CalculatorTool(Tool):
    """对算术表达式安全求值。

    仅允许数字与 + - * / // % ** 和括号；任何名字、属性、调用都被拒绝。
    除零等运行时错误会被捕获并写入 detail。
    """

    @property
    def name(self) -> str:
        return "calculator"

    def run(self, expression: str = "", **kwargs: Any) -> ToolResult:
        expr = (expression or "").strip()
        if not expr:
            return ToolResult(tool=self.name, detail="error: 空表达式")
        try:
            tree = ast.parse(expr, mode="eval")
            value = self._eval(tree.body)
            return ToolResult(tool=self.name, detail=f"{expr} = {value}")
        except ZeroDivisionError:
            return ToolResult(tool=self.name, detail=f"error: 除零 ({expr})")
        except (ValueError, SyntaxError, TypeError) as e:
            return ToolResult(tool=self.name, detail=f"error: 非法表达式 {expr!r}: {e}")
        except Exception as e:  # 兜底
            return ToolResult(tool=self.name, detail=f"error: {type(e).__name__}: {e}")

    def _eval(self, node: ast.AST):
        if isinstance(node, ast.Constant):  # 数字
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](self._eval(node.left), self._eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](self._eval(node.operand))
        raise ValueError(f"不支持的表达式节点: {type(node).__name__}")
