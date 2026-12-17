from uuid import UUID

from litestar import Request, Response, get, post
from litestar.di import NamedDependency
from litestar.exceptions import ValidationException
from litestar.params import FromPath
from litestar.status_codes import HTTP_202_ACCEPTED

from src.schemas import (
    Patent,
    TaskAccepted,
    TaskMetrics,
    TaskResult,
    TaskResultReference,
    TaskState,
    TaskSubmission,
)
from src.services.tasks import TaskService


async def _submit(
    request: Request, task_service: TaskService, submission: TaskSubmission | list[Patent]
) -> Response[TaskAccepted]:
    key = request.headers.get("Idempotency-Key")
    if key is not None and (not key.strip() or len(key) > 200):
        raise ValidationException(detail="Idempotency-Key must contain 1 to 200 characters")
    task_id = await task_service.submit(submission, key)
    return Response(
        content=TaskAccepted(task_id=task_id),
        status_code=HTTP_202_ACCEPTED,
        headers={"Location": f"/api/v1/tasks/{task_id}"},
    )


@post("/process", status_code=HTTP_202_ACCEPTED)
async def process_patents(
    data: list[Patent], request: Request, task_service: NamedDependency[TaskService]
) -> Response[TaskAccepted]:
    return await _submit(request, task_service, data)


@post("/api/v1/tasks", status_code=HTTP_202_ACCEPTED)
async def submit_task(
    data: TaskSubmission, request: Request, task_service: NamedDependency[TaskService]
) -> Response[TaskAccepted]:
    return await _submit(request, task_service, data)


@get("/api/v1/tasks/metrics")
async def task_metrics(task_service: NamedDependency[TaskService]) -> TaskMetrics:
    return await task_service.metrics()


@get("/api/v1/tasks/{task_id:uuid}")
async def task_status(
    task_id: FromPath[UUID], task_service: NamedDependency[TaskService]
) -> TaskState:
    return await task_service.get_task(task_id)


@get("/api/v1/tasks/{task_id:uuid}/result")
async def task_result(
    task_id: FromPath[UUID], task_service: NamedDependency[TaskService]
) -> TaskResult | TaskResultReference:
    return await task_service.get_result(task_id)
