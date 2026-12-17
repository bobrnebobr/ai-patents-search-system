import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SDK_MODULES = ("asyncpg", "faststream", "qdrant_client", "boto3", "botocore")


@pytest.mark.parametrize(
    ("layer", "forbidden"),
    [
        ("api", (*SDK_MODULES, "httpx", "src.messaging", "src.repositories")),
        (
            "services",
            (
                *SDK_MODULES,
                "aio_pika",
                "litestar",
                "mlflow",
                "torch",
                "src.clients.mlserver",
                "src.clients.qdrant",
                "src.clients.qdrant_index",
                "src.clients.s3",
                "src.messaging.broker",
                "src.messaging.publishers",
                "src.messaging.recovery",
                "src.messaging.subscribers",
                "src.messaging.topology",
            ),
        ),
    ],
)
def test_layer_dependencies(layer: str, forbidden: tuple[str, ...]) -> None:
    violations = []
    for path in sorted((ROOT / "src" / layer).rglob("*.py")):
        relative_path = path.relative_to(ROOT)
        package = ".".join(relative_path.parent.parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), package)
                modules = [f"{module}.{alias.name}" for alias in node.names]
            else:
                continue
            for module in modules:
                if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden):
                    violations.append(f"{relative_path}:{node.lineno}: {module}")

    assert not violations, "\n".join(violations)
