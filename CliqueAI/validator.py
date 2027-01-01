import asyncio
import copy
import random
import time
import traceback
from collections import defaultdict

import aiohttp
import bittensor as bt
from CliqueAI.chain.snapshot import Snapshot
from CliqueAI.commit_reveal import seal
from CliqueAI.graph.client import get_graph
from CliqueAI.graph.codec import GraphCodec
from CliqueAI.protocol import MaximumCliqueSealedGraph
from CliqueAI.scoring.clique_scoring import CliqueScoreCalculator
from CliqueAI.selection.miner_selector import MinerSelector
from CliqueAI.selection.problem_selector import ProblemSelector
from CliqueAI.transport.axon_requester import AxonRequester
from CliqueAI.transport.challenge_dispatcher import (
    dispatch_challenge,
    validate_commit_timeout,
)
from common.base import cliqueai_version
from common.base.utils.process import run_and_exit
from common.base.validator import BaseValidatorNeuron
from common.base.wandb_logging.model import WandbRunLogData


class Validator(BaseValidatorNeuron):
    """
    Your validator neuron class. You should use this class to define your validator's behavior. In particular, you should replace the forward function with your own logic.

    This class inherits from the BaseValidatorNeuron class, which in turn inherits from BaseNeuron. The BaseNeuron class takes care of routine tasks such as setting up wallet, subtensor, metagraph, logging directory, parsing config, etc. You can override any of the methods in BaseNeuron if you need to customize the behavior.

    This class provides reasonable default behavior for a validator such as keeping a moving average of the scores of the miners and using them to set weights at the end of each epoch. Additionally, the scores are reset for new hotkeys at the end of each epoch.
    """

    @classmethod
    def check_config(cls, config: "bt.Config"):
        # Fail at startup instead of raising on every forward() later.
        try:
            validate_commit_timeout(config.challenge.commit_timeout)
        except (TypeError, ValueError) as error:
            raise ValueError(f"challenge.commit_timeout is invalid: {error}") from error
        super().check_config(config)

    def __init__(self, config=None):
        super().__init__(config=config)

        if not self.config.wandb.off:
            self.wandb_client.init(version=cliqueai_version)

        self.forward_interval = self.config.forward.interval
        self.owner_hotkey = None
        self.snapshot = None

    def get_owner_hotkey(self):
        if self.owner_hotkey is None:
            self.owner_hotkey = self.subtensor.get_subnet_owner_hotkey(
                netuid=self.config.netuid
            )
        bt.logging.info(f"Owner hotkey: {self.owner_hotkey}")
        return self.owner_hotkey

    def resync_metagraph(self):
        super().resync_metagraph()
        try:
            snapshot_time = time.time()
            coldkeys = [
                self.subtensor.get_hotkey_owner(hotkey) for hotkey in self.hotkeys
            ]
            self.snapshot = Snapshot(
                netuid=self.config.netuid,
                epoch_length=self.config.neuron.epoch_length,
                block=self.block,
                owner_hotkey=self.get_owner_hotkey(),
                metagraph=self.metagraph,
                hotkeys=self.hotkeys,
                coldkeys=coldkeys,
                alpha_stakes=self.metagraph.alpha_stake,
            )
            bt.logging.info(
                f"Snapshot resync completed in {time.time() - snapshot_time} seconds"
            )
        except Exception as e:
            bt.logging.error(traceback.format_exc())
            bt.logging.error(f"Error during snapshot resync: {e}")
            self.snapshot = None

    async def forward(self):
        start_time = time.time()
        bt.logging.info(f"Validator forward started at {start_time}")

        if self.snapshot is None:
            bt.logging.warning("Snapshot is None. Skipping forward.")
            await asyncio.sleep(30)
            self.resync_metagraph()
            return

        miner_selector = MinerSelector(
            current_block=self.block,
            snapshot=self.snapshot,
        )
        problem_selector = ProblemSelector(
            miner_selector=miner_selector,
        )
        graph_codec = GraphCodec()

        # Problem Selection
        problem = problem_selector.select_problem()
        time_limit = problem_selector.select_time_limit(problem)
        try:
            graph = await get_graph(
                wallet=self.wallet,
                netuid=self.config.netuid,
                label=problem.label,
                time_limit=time_limit,
                number_of_nodes_min=problem.vertex_range.min,
                number_of_nodes_max=problem.vertex_range.max,
                number_of_edges_min=problem.edge_range.min,
                number_of_edges_max=problem.edge_range.max,
            )
        except Exception as e:
            bt.logging.error(f"Error fetching graph: {e}")
            await asyncio.sleep(30)
            return
        bt.logging.info(f"Selected problem: {problem}, Time limit: {time_limit}")

        try:
            if not graph.uuid or len(graph.uuid) > 64:
                raise ValueError("invalid challenge uuid")
            if not (
                problem.vertex_range.min
                <= graph.number_of_nodes
                <= problem.vertex_range.max
            ):
                raise ValueError(f"invalid node count: {graph.number_of_nodes}")
            if len(graph.adjacency_list) != graph.number_of_nodes:
                raise ValueError("adjacency list length does not match node count")
            if any(
                type(neighbor) is not int
                or neighbor < 0
                or neighbor >= graph.number_of_nodes
                or neighbor == node
                for node, neighbors in enumerate(graph.adjacency_list)
                for neighbor in neighbors
            ):
                raise ValueError("adjacency list contains an invalid neighbor")

            # Shuffle the graph
            old_vertices = list(range(graph.number_of_nodes))
            new_vertices = copy.deepcopy(old_vertices)
            random.shuffle(new_vertices)
            vertex_map = dict(zip(old_vertices, new_vertices))
            bt.logging.debug(f"Vertex mapping (old -> new): {vertex_map}")

            new_adjacency_list = [[] for _ in range(graph.number_of_nodes)]
            for u in range(graph.number_of_nodes):
                new_u = vertex_map[u]
                mapped_neighbors = [vertex_map[v] for v in graph.adjacency_list[u]]
                new_adjacency_list[new_u] = sorted(mapped_neighbors)
            graph.adjacency_list = new_adjacency_list

            # Encode the graph
            adj_matrix = graph_codec.list_to_matrix(
                graph.adjacency_list, graph.number_of_nodes
            )
            encoded_matrix = graph_codec.encode_matrix(adj_matrix)
        except (KeyError, TypeError, ValueError) as error:
            bt.logging.error(f"Invalid graph challenge: {error}")
            await asyncio.sleep(30)
            return

        # Seal the graph
        sealed = seal(graph.uuid, encoded_matrix)
        bt.logging.info(f"Challenge UUID: {graph.uuid}")

        # Miner Selection
        selected_uids = miner_selector.sample_miner_uids(difficulty=problem.difficulty)
        bt.logging.info(f"Selected UIDs: {selected_uids}")
        axons = [self.metagraph.axons[uid] for uid in selected_uids]

        # querying.
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=256)
        ) as session:
            miners = await dispatch_challenge(
                axon_requester=AxonRequester(session=session, dendrite=self.dendrite),
                sealed=sealed,
                uuid=graph.uuid,
                axons=axons,
                time_limit=time_limit,
                commit_timeout=self.config.challenge.commit_timeout,
            )
        responses = [miner.clique for miner in miners]

        # Log the results for monitoring purposes.
        bt.logging.info(f"Received responses: {responses}")

        # Score the responses.
        clique_score_calculator = CliqueScoreCalculator(
            graph=graph,
            difficulty=problem.difficulty,
            responses=responses,
        )
        (
            rel,
            pr,
            omega,
            optimality,
            diversity,
            rewards,
        ) = clique_score_calculator.get_scores()
        bt.logging.debug(f"Rel: {rel}")
        bt.logging.debug(f"PR: {pr}")
        bt.logging.debug(f"Omega: {omega}")
        bt.logging.info(f"Optimality: {optimality}")
        bt.logging.info(f"Diversity: {diversity}")
        bt.logging.info(f"Rewards: {rewards}")

        # Update the scores.
        self.update_scores(rewards, selected_uids)

        if not self.config.wandb.off and len(selected_uids) > 0:
            selected_miner_hotkeys = [
                self.snapshot.hotkeys[uid] for uid in selected_uids
            ]
            selected_miner_coldkeys = [
                self.snapshot.coldkeys[uid] for uid in selected_uids
            ]

            self.wandb_client.log(
                WandbRunLogData(
                    timestamp=time.time(),
                    uuid=graph.uuid,
                    type=MaximumCliqueSealedGraph.__name__,
                    label=graph.label,
                    time_limit=time_limit,
                    difficulty=problem.difficulty,
                    number_of_nodes=graph.number_of_nodes,
                    adjacency_list=graph.adjacency_list,
                    encoded_matrix=encoded_matrix,
                    challenge_digest=sealed.digest,
                    challenge_sealed_matrix=sealed.payload,
                    challenge_key=sealed.key,
                    miner_uids=selected_uids,
                    miner_hotkeys=selected_miner_hotkeys,
                    miner_coldkeys=selected_miner_coldkeys,
                    miner_ans=responses,
                    miner_rel=rel,
                    miner_pr=pr,
                    miner_omega=omega,
                    miner_optimality=optimality,
                    miner_diversity=diversity,
                    miner_rewards=rewards,
                )
            )

        end_time = time.time()
        bt.logging.info(
            f"Validator forward completed in {end_time - start_time} seconds"
        )
        await asyncio.sleep(max(0, self.forward_interval - (end_time - start_time)))


def main():
    with Validator() as validator:
        bt.logging.info("Validator has started running.")
        while True:
            if validator.should_exit:
                bt.logging.info("Validator is exiting.")
                break
            time.sleep(1)


if __name__ == "__main__":
    run_and_exit(main)
