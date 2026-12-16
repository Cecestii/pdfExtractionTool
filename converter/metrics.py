"""Conservative comparison of prose and delimited LaTeX in Markdown."""
import re
import unicodedata
from difflib import SequenceMatcher

MATH = re.compile(
    r"(?<!\\)\$\$(.+?)(?<!\\)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|"
    r"(?<![\\$])\$(?!\$)(.+?)(?<!\\)\$(?!\$)", re.S
)


def formula_tokens(expression):
    expression = re.sub(r"\\(?:[,;:! ]|(?:quad|qquad|left|right)\b)", "", expression)
    expression = re.sub(r"\\[dt]frac\b", r"\\frac", expression)
    expression = re.sub(r"([_^])\s*\{([a-zA-Z0-9])\}", r"\1\2", expression)
    return tuple(re.findall(r"\\[a-zA-Z]+|\\.|[^\s]", expression))


def split_markdown(text, separate_math=True):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("### Schemi e figure della slide:", "")
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"^ {0,3}#{1,6}\s+", "", text, flags=re.M)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    formulas = []

    def collect(match):
        expression = next(group for group in match.groups() if group is not None)
        formulas.append(formula_tokens(expression))
        return " " if separate_math else expression

    text = MATH.sub(collect, text)
    return re.findall(r"\w+|[^\w\s]", text.casefold()), formulas


def compare(reference, candidate, annotated=True):
    expected, formulas = split_markdown(reference, annotated)
    actual, found = split_markdown(candidate, annotated)
    score = SequenceMatcher(None, expected, actual, autojunk=False).ratio() if expected else None
    result = {"similarity": score, "formula_similarity": None}
    if annotated and (formulas or found):
        matcher = SequenceMatcher(None, formulas, found, autojunk=False)
        matches = sum(block.size for block in matcher.get_matching_blocks())
        result.update(formula_similarity=matcher.ratio(), formulas_expected=len(formulas),
                      formulas_found=len(found), formulas_matched=matches)
    return result
