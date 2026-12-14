import re


_IDENTIFIER_PATTERN = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*\b")
_CAMEL_BOUNDARY_PATTERN = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)


def expand_identifiers(text: str) -> str:
    """Retain identifier spellings and append split component words.

    Snake_case and camelCase components are added for lexical matching while
    the original text remains unchanged in the returned string.
    """
    components: list[str] = []
    for identifier in _IDENTIFIER_PATTERN.findall(text):
        expanded = identifier.replace("_", " ")
        expanded = _CAMEL_BOUNDARY_PATTERN.sub(" ", expanded)
        if expanded != identifier:
            components.append(expanded)

    return f"{text} {' '.join(components)}"
