import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


class XORNetBase:
    data = [
        ([0, 0], 0),
        ([0, 1], 1),
        ([1, 0], 1),
        ([1, 1], 0)
    ]

    def __init__(self):
        self.weights = 2*[None]
        self.x = None
        self.fx_hidden = None
        self.y = None

    def init_random(self, seed=None):
        rng = np.random.default_rng()
        if seed is not None:
            rng.seed(seed)

        self.weights = [rng.uniform(-1, 1, dim) for dim in ((2, 3), (1, 3))]

    def init_weights(self, weights):
        self.weights[0] = weights[0]
        self.weights[1] = weights[1]

    def show(self):
        G = nx.DiGraph()

        layers = {
            "Input Layer": ["x1", "x2"],
            "Hidden Layer": ["N1", "N2"],
            "Output Layer": ["N3"],
            "Output": ["y"],
            "Bias": ["B_hidden1", "B_hidden2", "B_output"]
        }

        edges = [
            ("x1", "N1"), ("x1", "N2"), ("x2", "N1"), ("x2", "N2"), ("N1", "N3"), ("N2", "N3"),
            ("B_hidden1", "N1"), ("B_hidden2", "N2"), ("B_output", "N3"), ("N3", "y")
        ]

        for layer, nodes in layers.items():
            for node in nodes:
                G.add_node(node, layer=layer)

        pos = {
            "x1": (0, 2), "x2": (0, 1),
            "N1": (1, 2), "N2": (1, 1),
            "N3": (2, 1.5),
            "y":  (2.5, 1.5),
            "B_hidden1": (0, 2.5),
            "B_hidden2": (0, 0.5),
            "B_output": (1, 1.5)
        }

        node_labels = {
            "x1": "x1",
            "x2": "x2",
            "N1": "N1",
            "N2": "N2",
            "N3": "N3",
            "y": "",
            "B_hidden1": "-1",
            "B_hidden2": "-1",
            "B_output": "-1"
        }
        if self.x is not None and self.fx_hidden is not None:
            node_labels.update({
                "x1": f"{self.x[0]}",
                "x2": f"{self.x[1]}",
                "N1": f"{self.fx_hidden[0]:.5f}",
                "N2": f"{self.fx_hidden[1]:.5f}",
            })

        edge_labels = {
            ("x1", "N1"): "w11",
            ("x1", "N2"): "w12",
            ("x2", "N1"): "w21",
            ("x2", "N2"): "w22",
            ("N1", "N3"): "w11",
            ("N2", "N3"): "w21",
            ("N3", "y"): "y",
            ("B_hidden1", "N1"): "b1",
            ("B_hidden2", "N2"): "b2",
            ("B_output", "N3"): "b1"
        }

        if self.weights[0] is not None and self.weights[1] is not None:
            edge_labels.update({
                ("x1", "N1"): f"{self.weights[0][0, 0]:.5f}",
                ("x1", "N2"): f"{self.weights[0][0, 1]:.5f}",
                ("x2", "N1"): f"{self.weights[0][1, 0]:.5f}",
                ("x2", "N2"): f"{self.weights[0][1, 1]:.5f}",
                ("N1", "N3"): f"{self.weights[1][0, 0]:.5f}",
                ("N2", "N3"): f"{self.weights[1][0, 1]:.5f}",
                ("B_hidden1", "N1"): f"{self.weights[0][0, 2]:.5f}",
                ("B_hidden2", "N2"): f"{self.weights[0][1, 2]:.5f}",
                ("B_output", "N3"): f"{self.weights[1][0, 2]:.5f}"
            })

        if self.y is not None:
            edge_labels[("N3", "y")] = f"{self.y:.5f}"

        G.add_edges_from(edges)

        plt.figure(figsize=(8, 6))
        nx.draw_networkx_nodes(G, pos, nodelist=["x1", "x2", "B_hidden1", "B_hidden2", "B_output"],
                               node_size=300, node_color="red", alpha=0.6)

        nx.draw_networkx_nodes(G, pos, nodelist=["N1", "N2", "N3"], node_size=2000, node_color="skyblue", alpha=0.5)
        nx.draw_networkx_nodes(G, pos, nodelist=["y"], alpha=0)

        nx.draw_networkx_edges(G, pos, arrows=True)

        nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=10)

        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8, label_pos=0.7)

        plt.title("XOR Neural Network")
        plt.axis("off")
        plt.show()

    def __str__(self):
        return "\n".join([f"{i+1}. Schicht: \n{w}" for i, w in enumerate(self.weights)])

    def __repr__(self):
        return str(self)

    @staticmethod
    def graph_loss(losses):
        plt.plot(losses)
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Training Loss over Epochs')
        plt.ylim(0, max(losses) + 0.1)
        plt.grid(True)
        plt.show()
