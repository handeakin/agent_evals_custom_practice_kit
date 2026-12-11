
import ast
import operator

def _safe_math(node):
    """Calculates + - * / on numbers without Python's built-in eval function. Not part of the exercise."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.USub: operator.neg}
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in ops:
        return ops[type(node.op)](_safe_math(node.left), _safe_math(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
        return ops[type(node.op)](_safe_math(node.operand))
    raise ValueError("unsupported expression")
