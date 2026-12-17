from uuid import UUID

from litestar import Response, get, post
from litestar.di import NamedDependency
from litestar.exceptions import NotFoundException
from litestar.params import FromPath
from litestar.status_codes import HTTP_200_OK

from src.schemas.agent import AgentChatRequest, AgentChatResponse
from src.services.agent import PatentAgent
from src.services.patent_downloads import PatentDownloads
from src.services.search import PatentSearchService


@post("/api/v1/agent/chat", status_code=HTTP_200_OK, tags=["Agent"])
async def agent_chat(
    data: AgentChatRequest,
    patent_agent: NamedDependency[PatentAgent],
    patent_search_service: NamedDependency[PatentSearchService],
) -> AgentChatResponse:
    return await patent_agent.chat(data, patent_search_service)


@get("/api/v1/agent/downloads/{file_id:uuid}", tags=["Agent"], media_type="application/pdf")
async def agent_download(
    file_id: FromPath[UUID], patent_downloads: NamedDependency[PatentDownloads]
) -> Response[bytes]:
    result = patent_downloads.get(file_id)
    if result is None:
        raise NotFoundException(detail="PDF expired or was not found. Request the download again.")
    publication_id, data = result
    return Response(
        data,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{publication_id}.pdf"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
