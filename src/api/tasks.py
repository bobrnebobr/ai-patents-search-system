from litestar import Request, post
from litestar.exceptions import ServiceUnavailableException
from litestar.response import Response

from src.config import Settings
from src.pipeline.runtime import PipelineRuntime, QueueFullError
from src.pipeline.schemas import Patent, TaskAccepted, TaskMessage


@post("/process", status_code=202)
async def process_patents(
    data: list[Patent],
    request: Request,
    settings: Settings,
) -> TaskAccepted | Response:
    if not hasattr(request.app.state, "pipeline"):
        raise ServiceUnavailableException(
            detail="pipeline is disabled",
            headers={"Retry-After": str(settings.retry_after_seconds)},
        )
    runtime: PipelineRuntime = request.app.state.pipeline
    message = TaskMessage(patents=data)
    try:
        await runtime.submit(message)
    except QueueFullError as error:
        raise ServiceUnavailableException(
            detail="pipeline is overloaded; retry later",
            headers={"Retry-After": str(settings.retry_after_seconds)},
        ) from error
    return TaskAccepted(task_id=message.task_id)
