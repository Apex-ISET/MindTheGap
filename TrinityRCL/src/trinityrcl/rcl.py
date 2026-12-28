from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from tqdm import tqdm

from telemetry import TelemetryDataset
from trinityrcl.utils import cort, dwt


@dataclass
class Node:
    ntype: str
    id: str
    outn: list["Edge"] = field(default_factory=list)
    inn: list["Edge"] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.ntype}:{self.id}"

    def get_max_score(self, dst_type: str) -> float:
        scores = [edge.score for edge in self.outn if edge.dst.ntype == dst_type]
        return max(scores) if scores else 0.0

    def get_nodes_num(self, dst_type: str) -> int:
        return sum(1 for edge in self.outn if edge.dst.ntype == dst_type)


@dataclass
class Edge:
    src: Node
    dst: Node
    score: float

    def __post_init__(self) -> None:
        self.src.outn.append(self)
        self.dst.inn.append(self)


class TrinityRCL:
    def __init__(self, dataset: TelemetryDataset, config: dict[str, Any]) -> None:
        self.dataset = dataset
        self.config = config
        self.case_nodes: list[dict[str, Node]] = []
        self.case_edges: list[list[Edge]] = []
        self.nodes_list: list[list[str]] = []
        self.transition_matrices: list[np.ndarray] = []
        self.construct()

    def construct(self) -> None:
        for _, yentry, data in tqdm(list(self.dataset), desc="constructing graphs"):
            nodes: dict[str, Node] = {}
            edges: list[Edge] = []
            self._construct_case(nodes, edges, yentry, data)
            node_keys = list(nodes)
            matrix = self._build_transition(nodes, edges, node_keys)
            self.case_nodes.append(nodes)
            self.case_edges.append(edges)
            self.nodes_list.append(node_keys)
            self.transition_matrices.append(matrix)

    def _node(self, nodes: dict[str, Node], ntype: str, node_id: str) -> Node:
        key = f"{ntype}:{node_id}"
        if key not in nodes:
            nodes[key] = Node(ntype, node_id)
        return nodes[key]

    def _edge(self, nodes: dict[str, Node], edges: list[Edge], src_type: str, src_id: str, dst_type: str, dst_id: str, score: float) -> None:
        edges.append(Edge(self._node(nodes, src_type, src_id), self._node(nodes, dst_type, dst_id), float(score)))

    def _construct_case(self, nodes: dict[str, Node], edges: list[Edge], yentry: str, data: dict[str, Any]) -> None:
        fault = data.get("fault", {})
        hmetric = data.get("hmetric", {})
        smetric = data.get("smetric", {})
        trace = data.get("trace", {})
        deploy = data.get("deploy", {})
        entry_series = data.get("entry_series", [])
        metric_edge_scores = data.get("metric_edge_scores", {})
        fault_edge_scores = data.get("fault_edge_scores", {})

        services = set(deploy) | set(smetric) | set(trace) | {svc for dst in trace.values() for svc in dst} | {yentry}
        for service in sorted(s for s in services if s):
            self._node(nodes, "S", service)

        for src, dsts in trace.items():
            for dst, score in dsts.items():
                self._edge(nodes, edges, "S", src, "S", dst, score)

        for service, host in deploy.items():
            if f"S:{service}" in nodes:
                self._edge(nodes, edges, "S", service, "H", host, 0.0)

        for host, metrics in hmetric.items():
            if f"H:{host}" in nodes:
                for kpi in metrics:
                    self._edge(nodes, edges, "H", host, "M", f"{host}.{kpi}", 0.0)

        for host, faults in fault.items():
            if f"H:{host}" in nodes:
                for event_id in faults:
                    self._edge(nodes, edges, "H", host, "F", f"{host}.{event_id}", 0.0)

        alpha = float(self.config.get("alpha", 0.2))
        beta = float(self.config.get("beta", 0.5))
        gamma = float(self.config.get("gamma", 0.2))
        for edge in edges:
            if edge.src.ntype == "H" and edge.dst.ntype == "M":
                kpi = edge.dst.id.split(".", 1)[1]
                if metric_edge_scores:
                    edge.score = float(metric_edge_scores.get(edge.src.id, {}).get(kpi, 0.0))
                else:
                    edge.score = dwt(entry_series, hmetric.get(edge.src.id, {}).get(kpi, []))
        for edge in edges:
            if edge.src.ntype == "H" and edge.dst.ntype == "F":
                event_id = edge.dst.id.split(".", 1)[1]
                if fault_edge_scores:
                    edge.score = float(fault_edge_scores.get(edge.src.id, {}).get(event_id, 0.0))
                else:
                    edge.score = cort(entry_series, fault.get(edge.src.id, {}).get(event_id, []))
        for edge in edges:
            if edge.src.ntype == "S" and edge.dst.ntype == "H":
                mrm = edge.dst.get_max_score("M")
                mrf = edge.dst.get_max_score("F")
                total_fault_nodes = sum(s_edge.dst.get_nodes_num("F") for s_edge in edge.src.outn)
                ratio = 0.0 if total_fault_nodes == 0 else edge.dst.get_nodes_num("F") / total_fault_nodes
                edge.score = (1 - alpha) * ((1 - beta) * mrm + beta * mrf) + alpha * ratio
        for edge in edges:
            if edge.src.ntype == "S" and edge.dst.ntype == "S":
                edge.score = (1 - gamma) * edge.dst.get_max_score("H") + gamma * edge.score

    def _build_transition(self, nodes: dict[str, Node], edges: list[Edge], node_keys: list[str]) -> np.ndarray:
        size = len(node_keys)
        matrix = np.zeros((size, size), dtype=float)
        index = {key: idx for idx, key in enumerate(node_keys)}
        for edge in edges:
            src = index[edge.src.key]
            dst = index[edge.dst.key]
            matrix[src, dst] = max(matrix[src, dst], edge.score)
        rho = float(self.config.get("rho", 0.5))
        missing_reverse = (matrix == 0) & (matrix.T > 0)
        matrix[missing_reverse] = rho * matrix.T[missing_reverse]
        if size:
            diag = np.maximum(0.0, matrix.max(axis=0) - matrix.max(axis=1))
            np.fill_diagonal(matrix, diag)
        if size:
            row_sums = matrix.sum(axis=1, keepdims=True)
            zero_rows = row_sums.flatten() == 0
            matrix[zero_rows, :] = 1.0 / size
            row_sums = matrix.sum(axis=1, keepdims=True)
            matrix = matrix / row_sums
            matrix = np.nan_to_num(matrix, nan=1.0 / size)
        return matrix

    def _rank_services(
        self,
        matrix: np.ndarray,
        nodes: dict[str, Node],
        node_keys: list[str],
        entry: str,
        restart_p: float,
    ) -> list[str]:
        if not node_keys:
            return []
        iterations = int(self.config.get("rwr_iterations", 100))
        tol = float(self.config.get("rwr_tolerance", 1e-10))
        entry_key = f"S:{entry}"
        entry_idx = node_keys.index(entry_key) if entry_key in node_keys else 0
        start = np.zeros(len(node_keys), dtype=float)
        start[entry_idx] = 1.0
        score = start.copy()
        for _ in range(iterations):
            nxt = float(restart_p) * start + (1 - float(restart_p)) * score.dot(matrix)
            if np.abs(nxt - score).sum() < tol:
                score = nxt
                break
            score = nxt
        ranked = sorted(zip(node_keys, score.tolist()), key=lambda item: item[1], reverse=True)
        return [nodes[key].id for key, _ in ranked if nodes[key].ntype == "S"]

    def rwr_ranked(self, restart_p: float) -> list[list[str]]:
        ypreds: list[list[str]] = []
        for matrix, nodes, node_keys, entry in tqdm(
            list(zip(self.transition_matrices, self.case_nodes, self.nodes_list, self.dataset.yentrys)),
            desc="rwring",
        ):
            ypreds.append(self._rank_services(matrix, nodes, node_keys, entry, restart_p))
        return ypreds

    def rwr(self, restart_p: float) -> list[list[str]]:
        ypreds: list[list[str]] = []
        for ranked in self.rwr_ranked(restart_p):
            preds = ranked[:5]
            while len(preds) < 5:
                preds.append(preds[-1] if preds else "")
            ypreds.append(preds)
        return ypreds


def get_topk(ytrues: list[str], ypreds: list[list[str]]) -> list[float]:
    if not ytrues:
        return [0.0] * 5
    counts = np.zeros(5, dtype=float)
    for ytrue, ypred in zip(ytrues, ypreds):
        for idx, pred in enumerate(ypred[:5]):
            if pred == ytrue:
                counts[idx:] += 1
                break
    return (counts / len(ytrues)).tolist()
