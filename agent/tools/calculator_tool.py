"""Safe calculator tool using AST-based expression evaluation."""
import ast
import math
import operator


# Allowed binary operators
_BINARY_OPS: dict = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

# Allowed unary operators
_UNARY_OPS: dict = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Allowed math functions and constants
_ALLOWED_NAMES: dict = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "sqrt": math.sqrt,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "ceil": math.ceil,
    "floor": math.floor,
    "round": round,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
}


def _eval_node(node: ast.AST) -> float:
    """Recursively evaluate an AST node safely."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_NAMES:
            return _ALLOWED_NAMES[node.id]
        raise ValueError(f"Unknown name '{node.id}'. Allowed: {', '.join(_ALLOWED_NAMES)}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BINARY_OPS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _BINARY_OPS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return _UNARY_OPS[op_type](_eval_node(node.operand))

    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in _ALLOWED_NAMES:
                func = _ALLOWED_NAMES[func_name]
                args = [_eval_node(a) for a in node.args]
                return func(*args)
            raise ValueError(f"Function '{func_name}' is not allowed.")
        raise ValueError("Only simple function calls are supported.")

    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression.

    Supports arithmetic operators (+, -, *, /, //, %, **) and math functions
    such as sin, cos, sqrt, log, exp, factorial, etc.

    Args:
        expression: A mathematical expression string (e.g. '2**10', 'sqrt(144)', 'sin(pi/2)').

    Returns:
        A string with the computed result or an error message.
    """
    expression = expression.strip()
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)

        # Format nicely: integers without decimal point
        if isinstance(result, float) and result.is_integer():
            formatted = str(int(result))
        elif isinstance(result, float):
            formatted = f"{result:.10g}"
        else:
            formatted = str(result)

        return f"{expression} = {formatted}"

    except ZeroDivisionError:
        return f"Error: Division by zero in '{expression}'."
    except ValueError as e:
        return f"Error: {e}"
    except SyntaxError:
        return f"Error: Invalid mathematical expression '{expression}'."
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"
