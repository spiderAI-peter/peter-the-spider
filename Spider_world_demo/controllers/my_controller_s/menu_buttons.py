import matplotlib.pyplot as plt
from matplotlib.widgets import Button

fitness_history = []
fitness_best = []
lost_progress = []

mutation_rate = 1 #%10
mutation_max_power = 0.2

pop_count =24 
run_ga = True
size = 2
fresh_hold = 9
generations = 5

def settings_menu():
    global pop_count, size, generations, run_ga

    values = {"pop": pop_count, "size": size, "gens": generations}

    options = {
        "pop":  ("Population", 2, 4, 300),
        "size": ("Tournament size", 1, 2, 10),
        "gens": ("Generations", 1, 1, 100),
    }

    fig = plt.figure(figsize=(6, 4))

    fig.suptitle("GA settings")

    buttons = []

    def add_buttons(position, lable, action):
        button = Button(fig.add_axes(position), lable)
        button.on_clicked(action)
        buttons.append(button)

    def add_row(key, y):
        name, step, low, high = options[key]
        text = fig.text(0.40, y + 0.04, f"{name}: {values[key]}", ha = "center")

        def change_ammount(ammount):
            values[key] = max(low, min(high, values[key] + ammount))
            text.set_text(f"{name}: {values[key]}")
            fig.canvas.draw_idle()

        add_buttons([0.70, y, 0.10, 0.10], "-", lambda event: change_ammount(-step))
        add_buttons([0.83, y, 0.10, 0.10], "+", lambda event: change_ammount(step))

    add_row("pop", 0.65)
    add_row("size", 0.48)
    add_row("gens", 0.31)

    add_buttons([0.35, 0.08, 0.30, 0.12], "Start", lambda event: plt.close(fig))

    mode = {"ga": run_ga}
    mode_button = Button(fig.add_axes([0.70, 0.08, 0.25, 0.12]), "GA + NN" if run_ga else "NN only")

    def toggle_mode(event):
        mode["ga"] = not mode["ga"]
        mode_button.label.set_text("GA + NN" if mode["ga"] else "NN only")
        fig.canvas.draw_idle()

    mode_button.on_clicked(toggle_mode)
    buttons.append(mode_button)
    fig.text(0.82, 0.22, "Mode", ha="center")


    plt.show()

    pop_count = values["pop"]
    size = min(values["size"], pop_count)
    generations = values["gens"]
    run_ga = mode["ga"]

    return pop_count, size, generations, run_ga