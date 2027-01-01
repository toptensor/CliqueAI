from collections import Counter
from typing import List

import numpy as np


class CliqueScoreCalculator:
    def __init__(
        self,
        adjacency_matrix: np.ndarray,
        difficulty: float,
        responses: List[List[int]],
    ):
        """
        Initializes the scoring calculator.

        Args:
        - adjacency_matrix (np.ndarray): The symmetric 0/1 matrix of the graph to
          validate against, with a zero diagonal.
        - difficulty (float): The difficulty level for scoring.
        - responses (List[List[int]]): List of node sets returned by miners.
        """
        self.adjacency_matrix = adjacency_matrix
        self.number_of_nodes = len(adjacency_matrix)
        self.difficulty = difficulty
        self.responses = responses
        self.valid = np.array(
            [1 if self.is_valid_maximum_clique(r) else 0 for r in responses]
        )

    def is_valid_maximum_clique(self, nodes: List[int]) -> bool:
        """
        Returns True if the given nodes form a clique in the graph.
        """
        node_set = set(nodes)
        # 0. Check if the node set is empty
        if len(node_set) == 0:
            return False

        # 1. Check for duplicates or out-of-range nodes
        if len(node_set) != len(nodes):
            return False
        if not node_set.issubset(range(self.number_of_nodes)):
            return False

        # 2. Check if all pairs of nodes are connected (i.e., form a clique)
        rows = self.adjacency_matrix[nodes]
        if np.count_nonzero(rows[:, nodes]) != len(nodes) * (len(nodes) - 1):
            return False

        # 3. Check if any other node can be added to form a larger clique
        return not rows.all(axis=0).any()

    def optimality(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate the optimality scores for each response.
        """
        val = self.valid
        size = np.array([len(response) for response in self.responses]) * val
        zeros = np.zeros(len(self.responses))
        if len(size) == 0:
            return zeros, zeros, zeros, zeros

        max_size = np.max(size)
        if max_size <= 0:
            return zeros, zeros, zeros, zeros

        rel = size / max_size
        pr = np.array([np.sum(size > size[i]) / len(size) for i in range(len(size))])

        omega = np.zeros(len(self.responses))
        for i, valid in enumerate(val):
            if valid:
                omega[i] = np.exp(-pr[i] / rel[i])

        max_omega = np.max(omega)
        if max_omega == 0:
            return rel, pr, omega, omega
        omega_normalized = omega / max_omega
        return rel, pr, omega, omega_normalized

    def diversity(self) -> np.ndarray:
        """
        Calculate the diversity scores for each response.
        """
        val = self.valid

        canonical_responses = [tuple(sorted(r)) for r in self.responses]
        counts = Counter(canonical_responses)
        unq = np.array([1 / counts[sol] for sol in canonical_responses])

        delta = val * unq
        if len(delta) == 0:
            return np.array([])

        max_delta = np.max(delta)
        if max_delta == 0:
            return delta
        delta_normalized = delta / max_delta
        return delta_normalized

    def get_scores(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute normalized scores.
        """
        rel, pr, omega, optimality = self.optimality()
        diversity = self.diversity()

        rewards = optimality * (1 + self.difficulty) + diversity
        return rel, pr, omega, optimality, diversity, rewards
