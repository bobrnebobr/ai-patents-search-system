import argparse
import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings  # noqa: E402
from src.messaging.broker import PipelineRuntime  # noqa: E402
from src.messaging.errors import QueueFullError  # noqa: E402
from src.schemas import Patent, TaskMessage, TaskType  # noqa: E402
from src.schemas.patents import validate_index_patents  # noqa: E402


async def publish(path: Path, task_type: TaskType = "CLASSIFY_PATENTS") -> None:
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file does not exist: {path}")

    settings = Settings()
    runtime = PipelineRuntime(settings)
    published = 0
    retries = 0
    print(f"Publishing {path} to queue {settings.task_queue!r}", flush=True)
    await runtime.start()
    try:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    patent = Patent.model_validate(json.loads(line))
                    if task_type == "INDEX_PATENTS":
                        validate_index_patents([patent])
                except ValueError as error:
                    raise ValueError(f"invalid patent at {path}:{line_number}: {error}") from error
                message = TaskMessage(task_type=task_type, patents=[patent])
                message_retries = 0
                while True:
                    try:
                        await runtime.submit(message)
                        published += 1
                        if published == 1 or published % 25 == 0:
                            print(
                                f"Published {published} patents; "
                                f"retries due to full queue: {retries}",
                                flush=True,
                            )
                        break
                    except QueueFullError:
                        retries += 1
                        message_retries += 1
                        if message_retries == 1 or message_retries % 10 == 0:
                            print(
                                f"Queue is full; patent {line_number} is waiting "
                                f"({message_retries} retries)",
                                file=sys.stderr,
                                flush=True,
                            )
                        await asyncio.sleep(settings.retry_after_seconds)
    finally:
        await runtime.stop()
    print(f"Done: published {published} patents with {retries} retries", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument(
        "--task-type",
        choices=("CLASSIFY_PATENTS", "INDEX_PATENTS"),
        default="CLASSIFY_PATENTS",
    )
    args = parser.parse_args()
    try:
        asyncio.run(publish(args.jsonl, args.task_type))
    except KeyboardInterrupt:
        print("Publication interrupted", file=sys.stderr)
        raise SystemExit(130) from None
