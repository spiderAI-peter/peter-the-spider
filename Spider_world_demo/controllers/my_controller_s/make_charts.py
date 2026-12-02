import matplotlib.pyplot as plt
import networkx as nx

def av_fit_chart(fitness_history):
    plt.plot(fitness_history)

    plt.xlabel("Generation")
    plt.ylabel("Average Fitness")
    plt.title("Average Fitness per Generation")

    plt.show()
    
def best_fit_chart(fitness_high):
    plt.plot(fitness_high)

    plt.xlabel("Generation")
    plt.ylabel("Highest Fitness")
    plt.title("Highest fitness per Generation")

    plt.show()
    
def best_fit_chart(loss):
    plt.plot(loss)

    plt.xlabel("Sample")
    plt.ylabel("Loss value")
    plt.title("Loss for each Sample")

    plt.show()
    
def display_fam_tree(tree):

    if tree is None:
        print("No individual found.")
        return

    graph = nx.DiGraph()
    positions = {}
    labels = {}
    fitness_values = []
    leaf_count = [0]

    def build_tree(individual, path, depth):

        if individual is None:
            return

        node = path

        graph.add_node(node)

        labels[node] = (
            f"ID: {individual['id']}\n"
            f"Fitness: {individual['fitness']:.2f}"
        )

        fitness_values.append(individual["fitness"])

        parents = []

        for parent_name in ("mother", "father"):
            parent = individual[parent_name]

            if parent is not None:
                parent_path = path + "." + parent_name

                build_tree(parent, parent_path, depth + 1)

                graph.add_edge(parent_path, node)
                parents.append(parent_path)

        # Position nodes underneath their offspring
        if parents:
            x_positions = [positions[p][0] for p in parents]
            x = sum(x_positions) / len(x_positions)
        else:
            x = leaf_count[0]
            leaf_count[0] += 1

        positions[node] = (x, -depth)

    build_tree(tree, "root", 0)

    fig, ax = plt.subplots(figsize=(12, 8), layout="constrained")

    nx.draw(
        graph,
        positions,
        ax=ax,
        labels=labels,
        with_labels=True,
        node_size=5000,
        node_color=fitness_values,
        cmap=plt.cm.turbo,
        font_size=8,
        font_weight="bold",
        arrows=False
    )

    plt.title("Spider Evolutionary Family Tree")
    plt.colorbar(
        plt.cm.ScalarMappable(
            cmap=plt.cm.turbo,
            norm=plt.Normalize(
                min(fitness_values),
                max(fitness_values) if max(fitness_values) != min(fitness_values)
                else min(fitness_values) + 1
            )
        ),
        ax = ax,
        label="Fitness"
    )

    plt.axis("off")
    plt.show()