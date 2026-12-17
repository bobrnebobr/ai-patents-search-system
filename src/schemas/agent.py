from pydantic import BaseModel, ConfigDict, Field

MAX_HISTORY_TURNS = 5
MAX_HISTORY_ANSWER_LENGTH = 4000


class PatentSource(BaseModel):
    publication_id: str = Field(min_length=1, max_length=200)
    title: str = Field(max_length=1000)


class AgentChatTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    answer: str = Field(max_length=MAX_HISTORY_ANSWER_LENGTH)
    sources: list[PatentSource] = Field(default_factory=list, max_length=15)
    search_performed: bool = False


class AgentChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=4000)
    history: list[AgentChatTurn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)


class PatentDownload(BaseModel):
    publication_id: str
    download_url: str


class AgentChatResponse(BaseModel):
    answer: str
    search_queries: list[str]
    sources: list[PatentSource]
    history: list[AgentChatTurn]
    downloads: list[PatentDownload] = Field(default_factory=list)
