from common.base.wandb_logging.base import SignedRequest
from pydantic import BaseModel, Field

MAX_TIME_LIMIT = 60.0


class GraphPayload(BaseModel):
    timestamp: float
    hotkey: str
    uuid: str
    netuid: int
    validator_version: str


ValidatorGraphRequest = SignedRequest[GraphPayload]


class LambdaGraph(BaseModel):
    uuid: str
    label: str
    number_of_nodes: int
    adjacency_list: list[list[int]] = Field(default_factory=list)
    encoded_matrix: str = ""
    difficulty: float = Field(ge=0.0, le=1.0)
    time_limit: float = Field(gt=0.0, le=MAX_TIME_LIMIT)
