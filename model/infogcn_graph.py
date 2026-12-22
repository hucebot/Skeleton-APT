import numpy as np


def get_adjacency_matrix(edges, num_nodes):
    a = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for edge in edges:
        a[edge] = 1.0
    return a


def edge2mat(link, num_node):
    a = np.zeros((num_node, num_node))
    for i, j in link:
        a[j, i] = 1
    return a


class NTUGraph:
  num_node = 25

  def __init__(self):
    inward_ori_index = [
        (2, 1), (2, 21), (21, 3), (3, 4),
        (21, 5), (5, 6), (6, 7), (7, 8), (8, 23), (23, 22),
        (21, 9), (9, 10), (10, 11), (11, 12), (12, 25), (25, 24),
        (1, 13), (13, 14), (14, 15), (15, 16),
        (1, 17), (17, 18), (18, 19), (19, 20),
    ]
    inward = [(i - 1, j - 1) for (i, j) in inward_ori_index]
    outward = [(j, i) for (i, j) in inward]
    self.A_outward_binary = get_adjacency_matrix(outward, self.num_node)


class UCLAGraph:
  num_node = 20

  def __init__(self):
    inward_ori_index = [
        (1, 2), (2, 3), (4, 3), (5, 3), (6, 5), (7, 6),
        (8, 7), (9, 3), (10, 9), (11, 10), (12, 11), (13, 1),
        (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18),
        (20, 19),
    ]
    inward = [(i - 1, j - 1) for (i, j) in inward_ori_index]
    outward = [(j, i) for (i, j) in inward]
    self.A_outward_binary = get_adjacency_matrix(outward, self.num_node)


GRAPH_REGISTRY = {
    "ntu_rgb_d": NTUGraph,
    "graph.ntu_rgb_d.Graph": NTUGraph,
    "ucla": UCLAGraph,
    "graph.ucla.Graph": UCLAGraph,
}


def get_graph(name: str):
    if name not in GRAPH_REGISTRY:
        raise ValueError(f"Unknown InfoGCN graph {name!r}. Available: {sorted(GRAPH_REGISTRY)}")
    return GRAPH_REGISTRY[name]()
