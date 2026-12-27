"""Conservative, model-free query equivalence checks. No expression evaluation."""
import ast
import re


def arithmetic(query):
    text = query.lower().strip().rstrip('?').strip()
    text = re.sub(r'^(what is|calculate|compute|evaluate)\s+', '', text)
    for word, symbol in [('plus', '+'), ('minus', '-'), ('times', '*'), ('divided by', '/')]:
        text = text.replace(word, symbol)
    if len(text) > 256 or not re.fullmatch(r'[\d\s.()+*/%-]+', text):
        return None
    try:
        tree = ast.parse(text, mode='eval')
        allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                   ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.UAdd, ast.USub)
        nodes = list(ast.walk(tree))
        if len(nodes) > 64 or any(not isinstance(n, allowed) for n in nodes):
            return None
        if any(isinstance(n, ast.Constant) and type(n.value) not in (int, float) for n in nodes):
            return None
        return ast.dump(tree, include_attributes=False)
    except (SyntaxError, ValueError, RecursionError):
        return None


def eligible(query):
    # Structured material requires exact or supported AST matching. This intentionally
    # sacrifices recall for dates, versions, units, code, comparisons and quantities.
    return not re.search(r'\d|[^\w\s?,.!\'-]|\b(not|no|never|without|except|only|before|after|less|more|at least|at most|convert)\b|n\x27t\b', query.lower())


def verify(left, right):
    if left == right:
        return True
    a, b = arithmetic(left), arithmetic(right)
    if a is not None or b is not None:
        return a is not None and a == b
    if not eligible(left) or not eligible(right):
        return False
    # A lexical constraint check is deliberately conservative; embedding proximity
    # alone cannot establish entity or argument-role equivalence.
    stop = {'what', 'is', 'an', 'a', 'the', 'define', 'explain', 'please', 'me', 'tell', 'about'}
    def words(s):
        return tuple(w for w in re.findall(r"[a-z]+", s.lower()) if w not in stop)
    return bool(words(left)) and words(left) == words(right)
