import time
import uuid

import bittensor as bt
import httpx
from CliqueAI.graph.model import GraphPayload, LambdaGraph, ValidatorGraphRequest
from common.base.consts import LAMBDA_URL


async def get_graph(
    wallet: bt.Wallet, netuid: int, validator_version: str
) -> LambdaGraph:
    """
    This function is called by the validator to get a graph.

    Args:
        wallet (bt.Wallet): Validator wallet.
    """
    url = f"{LAMBDA_URL}/graph/lambda"
    payload = GraphPayload(
        timestamp=time.time(),
        hotkey=wallet.hotkey.ss58_address,
        uuid=str(uuid.uuid4()),
        netuid=netuid,
        validator_version=validator_version,
    )
    signature = wallet.hotkey.sign(payload.model_dump_json()).hex()
    body = ValidatorGraphRequest(
        payload=payload,
        signature=signature,
    )
    async with httpx.AsyncClient(timeout=httpx.Timeout(60)) as client:
        response = await client.post(url, json=body.model_dump())
        response.raise_for_status()
        return LambdaGraph.model_validate(response.json())
