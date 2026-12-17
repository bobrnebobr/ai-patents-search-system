def classification_text(title: str, abstract: str) -> str:
    return f"{title}. {abstract}"


def document_text(title: str, abstract: str) -> str:
    return f"{title.strip()}\n{abstract.strip()}"
