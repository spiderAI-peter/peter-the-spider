import matplotlib.pyplot as plt
import networkx as nx

# Average fitness chart
def av_fit_chart(fitness_history):
    # Plots the average fitness per each generation
    plt.plot(fitness_history)

    plt.xlabel("Generation")
    plt.ylabel("Average Fitness")
    plt.title("Average Fitness per Generation")

    plt.show()

def best_fit_chart(fitness_high):
    # Plots the highest fitness for each generation
    plt.plot(fitness_high)

    plt.xlabel("Generation")
    plt.ylabel("Highest Fitness")
    plt.title("Highest fitness per Generation")

    plt.show()

def loss_chart(loss):
    plt.plot(loss)

    plt.xlabel("Sample")
    plt.ylabel("Loss value")
    plt.title("Loss for each Sample")

    plt.show()
    
def display_fam_tree(tree):

    # Checks whether the individual provided is valid
    if tree is None:
        print("No individual found.")
        return

    graph = nx.DiGraph()
    positions = {}
    labels = {}
    fitness_values = []
    # Count of individuals without parents
    leaf_count = [0]

    # Path = unique identifier for the individual's position in the tree
    # Depth = how many generations away the individual is
    def build_tree(individual, path, depth):

        if individual is None:
            return

        # Uses the individual's path as its node identifier
        node = path

        graph.add_node(node)

        # Fitness is rounded to 2 decimal points for readability
        labels[node] = (
            f"ID: {individual['id']}\n"
            f"Fitness: {individual['fitness']:.2f}"
        )

        # These values are later used to colour the nodes
        fitness_values.append(individual["fitness"])

        parents = []

        for parent_name in ("mother", "father"):
            parent = individual[parent_name]

            if parent is not None:
                # Creates a path for the parent
                parent_path = path + "." + parent_name

                # Recursivly builds parent's part of the tree and their offspring
                # Recursive - builds backwards so tree can be made without 
                # having to know how many generations exist beforehand
                build_tree(parent, parent_path, depth + 1)

                graph.add_edge(parent_path, node)
                parents.append(parent_path)

        # Position nodes underneath their offspring
        if parents:
            # Finds position of the parents
            x_positions = [positions[p][0] for p in parents]
            # Places the individual halfway between their parents
            x = sum(x_positions) / len(x_positions)
        else:
            # If the individual has no parents - assigns the next horizontal position
            x = leaf_count[0]
            # Counts the number without parents
            leaf_count[0] += 1

        positions[node] = (x, -depth)

    # Starts building the family tree from the original individual
    build_tree(tree, "root", 0)

    # Creates the figure and axes for displaying the family tree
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
    # Colour scale showing the relationship between colour and fitness
    plt.colorbar(
        plt.cm.ScalarMappable(
            # Uses the same colour gradient as the family tree
            cmap=plt.cm.turbo,
            # Sets min/max fitness values for the colour scale
            norm=plt.Normalize(
                min(fitness_values),
                # Prevents an error if every individual has the same fitness value
                max(fitness_values) if max(fitness_values) != min(fitness_values)
                else min(fitness_values) + 1
            )
        ),
        # Places the colour scale alongside the family tree
        ax = ax,
        # Label for the colour scale
        label="Fitness"
    )

    # Removes the graph axes visually to make it easier to see
    plt.axis("off")
    plt.show()