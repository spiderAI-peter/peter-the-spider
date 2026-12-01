import math
import random as rd
import json
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from controller import Robot

from spider_class import spider
from NN import SpiderNN, create_input, calculate_loss

# =========================================================
# INITIALISE ROBOT
# =========================================================

robot = Robot()

timestep = int(robot.getBasicTimeStep())


# =========================================================
# LEGS
# =========================================================

right_legs = ["R1", "R2", "R3", "R4"]
left_legs  = ["L1", "L2", "L3", "L4"]

all_legs = right_legs + left_legs



# =========================================================
# TARGET STANDING POSITION
# =========================================================

TARGET_ANGLES = {

    "R": {
        "hip_joint": 0.0,
        "thigh_joint": 1.07,
        "knee_joint": -0.58
    },

    "L": {
        "hip_joint": 0.0,
        "thigh_joint": -1.07,
        "knee_joint": 0.58
    }
}



# =========================================================
# GPS
# =========================================================

gps = robot.getDevice("gps")

if gps is None:
    print("ERROR: GPS not found!")
    exit()

gps.enable(timestep)






# =========================================================
# MOTOR SETTINGS
# =========================================================

MOTOR_VELOCITY = 1.5

# Small movement made each cycle.
#
# 0.5 degrees is deliberately small so that we can
# observe the effect on the actual robot height.
#
LOWER_STEP = math.radians(0.5)


# =========================================================
# GET MOTORS
# =========================================================

motors = {}

for side, leg_list in [
    ("R", right_legs),
    ("L", left_legs)
]:

    for leg in leg_list:

        for joint_type in [
            "hip_joint",
            "thigh_joint",
            "knee_joint"
        ]:

            motor_name = f"{leg}_{joint_type}"

            motor = robot.getDevice(motor_name)

            if motor:

                motors[motor_name] = motor
                motor.setVelocity(MOTOR_VELOCITY)

            else:

                print(
                    f"WARNING: Motor '{motor_name}' not found!"
                )


# =========================================================
# SET INITIAL STANDING POSITION
# =========================================================

print("")
print("==============================================")
print("SETTING INITIAL STANDING POSITION")
print("==============================================")


for side, leg_list in [
    ("R", right_legs),
    ("L", left_legs)
]:

    angles = TARGET_ANGLES[side]

    for leg in leg_list:

        motors[
            f"{leg}_hip_joint"
        ].setPosition(
            angles["hip_joint"]
        )

        motors[
            f"{leg}_thigh_joint"
        ].setPosition(
            angles["thigh_joint"]
        )

        motors[
            f"{leg}_knee_joint"
        ].setPosition(
            angles["knee_joint"]
        )


# =========================================================
# WAIT FOR STANDING POSITION
# =========================================================

print("Waiting for standing position...")

for _ in range(
    int(3.0 * 1000 / timestep)
):

    if robot.step(timestep) == -1:
        exit()


# =========================================================
# READ INITIAL GPS HEIGHT
# =========================================================

position = gps.getValues()

current_z = position[2]



print("")
print("==============================================")
print("INITIAL GPS POSITION")
print("==============================================")
print(
    f"X = {position[0]:.4f} m"
)
print(
    f"Y = {position[1]:.4f} m"
)
print(
    f"Z = {position[2]:.4f} m"
)

print("")
print(
    f"Target Z = 0.3000 m"
)
print(
    f"Current Z = {current_z:.4f} m"
)


# =========================================================
# CURRENT JOINT TARGETS
# =========================================================

right_thigh = TARGET_ANGLES["R"]["thigh_joint"]
right_knee = TARGET_ANGLES["R"]["knee_joint"]

left_thigh = TARGET_ANGLES["L"]["thigh_joint"]
left_knee = TARGET_ANGLES["L"]["knee_joint"]


# =========================================================
# LOWER ROBOT
# =========================================================

print("")
print("==============================================")
print("LOWERING ROBOT")
print("==============================================")
print("")


TARGET_Z = 0.300


while robot.step(timestep) != -1:

    # -----------------------------------------------------
    # READ GPS
    # -----------------------------------------------------

    position = gps.getValues()

    current_z = position[2]


    # -----------------------------------------------------
    # CHECK WHETHER TARGET HEIGHT HAS BEEN REACHED
    # -----------------------------------------------------

    if current_z >= TARGET_Z:

        print("")
        print("==============================================")
        print("TARGET HEIGHT REACHED")
        print("==============================================")

        print(
            f"GPS Z = {current_z:.4f} m"
        )

        break


    # -----------------------------------------------------
    # LOWER THE LEGS
    # -----------------------------------------------------
    #
    # Right side:
    #   thigh becomes more positive
    #   knee becomes more negative
    #
    # Left side:
    #   thigh becomes more negative
    #   knee becomes more positive
    #
    # This increases the absolute movement symmetrically.
    #
    # -----------------------------------------------------

    right_thigh += LOWER_STEP
    right_knee -= LOWER_STEP

    left_thigh -= LOWER_STEP
    left_knee += LOWER_STEP


    # -----------------------------------------------------
    # COMMAND RIGHT LEGS
    # -----------------------------------------------------

    for leg in right_legs:

        motors[
            f"{leg}_thigh_joint"
        ].setPosition(
            right_thigh
        )

        motors[
            f"{leg}_knee_joint"
        ].setPosition(
            right_knee
        )


    # -----------------------------------------------------
    # COMMAND LEFT LEGS
    # -----------------------------------------------------

    for leg in left_legs:

        motors[
            f"{leg}_thigh_joint"
        ].setPosition(
            left_thigh
        )

        motors[
            f"{leg}_knee_joint"
        ].setPosition(
            left_knee
        )


    # -----------------------------------------------------
    # REPORT POSITION
    # -----------------------------------------------------

    print(
        f"Z = {current_z:.4f} m | "
        f"R thigh = {math.degrees(right_thigh):.2f}° | "
        f"R knee = {math.degrees(right_knee):.2f}° | "
        f"L thigh = {math.degrees(left_thigh):.2f}° | "
        f"L knee = {math.degrees(left_knee):.2f}°"
    )


# =========================================================
# GA start 
# =========================================================

target_x_y_cords = [5.0,0.0]
hight_z_cords = 2
fall_alowed = 0.05
inprovement_progress = 10.0
inprovement_height = 2.0
fall_penelty = 0.5

def distance_from_target(pos):
    flat = [i for i in range(3) if i != hight_z_cords]
    return math.sqrt(sum((pos[i] - t) ** 2 for i, t in zip(flat, target_x_y_cords)))


class spider ():

#this is what the individual "creature" holds
#some things to id it and track where it came from
#then the genes code such that 
#after will be the items that will be recored during the sim
#last is just the fitness code

#note parents will look like a tree in the end
#not add more with fitness not all the stuff we need 
#again fit function is NOT done
    def __init__(self,generation, number,parent1 = None, parent2 = None,genes = None):
        self.id=  f"G{generation}-R{number}"
        #"G1-R10"
        
        self.generation = generation
        
        self.mother = parent1
        self.father = parent2
        
        self.genes = self.new_or_given(genes)
                        
                
        #for fitness evaluation
        self.hights  = []
        self.distance = 0
        self.starting_z = 0.3
        self.start_distance = 1.0
        self.fallen = False


                
        self.fitness = 0
        
#creates angles values at random 
    def randam_rads(self):
        frame = []
        for _ in range (0,24):
            frame.append(rd.uniform(-0.3, 0.3))
        return frame

#determinds if there are now genes and need to make new ones
#or if it can just return the already made genes
#when making a new one to start for now the spiders genes are 12 frames that will be 
#cycled 25 times 
#note: if this does not work the first thing you can do is make it the full 300 
#could be slower but could make a big change
    def new_or_given(self,genes):
        
        if genes == None:
            frames = 12
            #should give x amount of frames 
            #so the list is 2D:
            # [[0.9,0.8,-0.6,....0.5],[0.6,.....],.....]
            # [12 x [24 x numbers]]
            return [self.randam_rads() for _ in range(0, frames)]
        else:
            return genes

#fitness functions 
#link to vid where some things could be based on e.g hight staying the same ish
#  - https://www.youtube.com/watch?v=NV8a4QJfHVg

#curently based on 
#  - keeping hight a on average constant 
#  - distance to make the thing move (z cord)

# note: need more prob after testing
# if it fall less points
# 
#this is not done and is almost meaninngless we need a proper one
#DO SOMETHING
    def fitness_f(self):
        #if nothings recorded yet it doesn't crash
        if len(self.hights) == 0:
            self.fitness = 0
            return
    
        #starting distance to the target
        start_distance = max(self.start_distance, 0.000001)

        #how well it did. 0 not good, 1 did what it needed to
        progress =max(0.0, start_distance - self.distance) / start_distance
    
        #how well the hight worked. 0 is not great and 1 is stedy
        hight_wrong = sum(abs(h - self.starting_z) for h in self.hights) / len(self.hights)
        hight_score = max(0.0, 1.0 - hight_wrong / fall_alowed)
    
        #gets the fitness then give penelty for falling
        score = inprovement_progress * progress + inprovement_height * hight_score
        if self.fallen:
         score *= fall_penelty
    
        self.fitness = score
    
    #record the genes for the NN training if fitness is good enough
    def record_in_with_high_fit(self, fresh_hold, filename="good_data.json"):
        if self.fitness >= fresh_hold:
            with open(filename, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "genes": self.genes,
                    "fitness": self.fitness,
                    "ID": self.id
                }) + "\n")

#reads the lines from the json file as genes for data training
def read_genes(filename="good_data.json"):
    try:
        with open(filename, "r", encoding="utf-8") as f:
            records = f.readlines()
    except FileNotFoundError:
        return None

    for line in reversed(records):
        try:
            record = json.loads(line)
            return record["genes"], record["ID"]
        except json.JSONDecodeError:
            continue

    return None

def read_training_genes (filename="good_data.json"):
    try:
        with open(filename, "r", encoding="utf-8") as f:
            records = f.readlines()
    except FileNotFoundError:
        return []

    all_genes = []
    seen = set()

    for line in records:
        try:
            genes = json.loads(line)["genes"]
        except (json.JSONDecodeError, KeyError):
            continue

        marker = json.dumps(genes) 
        if marker not in seen:
            seen.add(marker)
            all_genes.append(genes)

    return all_genes

def add_record_fitness(population):
    total = 0
    for ind in population:
       total += ind.fitness
    
    return total/len(population)

def find_individual(population,id):
    find = int(id.rsplit("R", 1)[1])
    for individual in population:
        if int(individual.id.rsplit("R", 1)[1]) == find:
            return individual
    return None

def fam_tree(population, id, max_generations=3):
    start = find_individual(population, id)

    if start is None:
        return None

    def store_individual(individual, generation):
        if individual is None:
            return None

        # Stop if we reach the generation limit
        if generation > max_generations:
            return None

        return {
            "id": individual.id,
            "fitness": individual.fitness,
            "mother": store_individual(individual.mother, generation + 1),
            "father": store_individual(individual.father, generation + 1),
        }

    return store_individual(start, 1)


#make size x for testing
#just the brackets of being randomly made 
#this can have repeats 
def make_tournament_backets (population, size):
    wins = []
    
    for _ in range (0,len(population),size):
        backets = []
        for _ in range (0,size):
            individual = rd.choice(population)
            backets.append(individual)
              
        wins.append(tournament(backets))
    
    return wins

#when give the amount of individules find the one with highest fit 
#value and selects them to win with the highest number
def tournament (backets):
    return max(backets, key=lambda individual: individual.fitness)

#given 2 partents and mix their genes around for each frame 
def crossbreeding (par1, par2):
    child1 = []
    child2 = []
    
    for x in range (len(par1)):
        #the part of the frame is split diffrent for fun 
        #if this breakes dont keep
        split = rd.randint(4,20)
        
        child1.append(par1[x][:split] + par2[x][split:]) 
        child2.append(par2[x][:split] + par1[x][split:]) 
        
        
    return child1, child2

#gives a random chance to mutate change as you pled
def mutation (child, rate, max_power):
    
    for frame in child:
        for i in range(len(frame)):
            if rd.randint(1,11) <= rate:
                frame[i] += rd.uniform(-max_power, max_power)
    return child
       
#just fun function put together to make a child
#first collect genes 
#crossbreed dem
#mutation 
#add 1 to gen counter for id
#then create the next individuals with group used as ID in the generation 
#G1-R3 for example is gen 1 and 3rd individual in gen
def make_child(winner1, winner2, group,mutation_rate, mutation_max_power):
    par1 = winner1.genes
    par2 = winner2.genes
    
    child1, child2 = crossbreeding (par1, par2)

    fin_child1 = mutation (child1,mutation_rate, mutation_max_power)
    fin_child2 = mutation (child2,mutation_rate, mutation_max_power)
    
    generation = winner1.generation + 1
    end_child1 = spider(generation, group, winner1, winner2, fin_child1 )
    end_child2 = spider(generation, group+1, winner1, winner2, fin_child2 )
    
    return end_child1, end_child2


def av_fit_chart(fitness_history):
    plt.plot(fitness_history)

    plt.xlabel("Generation")
    plt.ylabel("Average Fitness")
    plt.title("Average Fitness per Generation")

    plt.show()
    
def best_fit_chart(fitness_high):
    plt.plot(fitness_high)

    plt.xlabel("Generation")
    plt.ylabel("highest Fitness")
    plt.title("Highest fitness per Generation")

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
        node_size=2500,
        node_color=fitness_values,
        cmap=plt.cm.viridis,
        font_size=8,
        font_weight="bold",
        arrows=False
    )

    plt.title("Spider Evolutionary Family Tree")
    plt.colorbar(
        plt.cm.ScalarMappable(
            cmap=plt.cm.viridis,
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


fitness_history = []
fitness_best = []

mutation_rate = 1 #%10
mutation_max_power = 0.2

pop_count =24 
run_ga = True
size = 2
fresh_hold = 9

def settings_menue():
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



# =========================================================
# sim starts
# =========================================================

#things to know about sim
#you will need to recoded things for fitness 
#like the hight at x intivales 
#the distance it travled 
#if it fell 

#also when doing the moving remember 12 frames will be done 25 times for now 

gene_movement = 0.5 # this deffines the exstent of the legs movement
frame_time = 0.25 # this diefines how long the frame lasts 
cycles = 30 #  this is defining the number of cycles the frames should go thorgh 

generations = 5
fall_hight = 0.22 #this will define if the spider has fallen over

frame_steps = max(1, int(frame_time * 1000 / timestep)) # this should determin the number of steps that the spider takes per frame 

joint_types = ["hip_joint","thigh_joint","knee_joint"] # this is defining the types of joints 

joint_order = [f"{leg}_{joint}" for leg in all_legs for joint in joint_types] # this is deffining if the legs and joint are in joint types and in all legs 

standing_pose = {} # this is makeing an empty directory for the standing pose 

for leg in right_legs:
    standing_pose[f"{leg}_hip_joint"] = TARGET_ANGLES["R"]["hip_joint"] # this is adding the right hip joint into the standing pose directory 
    standing_pose[f"{leg}_thigh_joint"] = right_thigh # this adds right thight to the standing pose directory 
    standing_pose[f"{leg}_knee_joint"] = right_knee # this adds right knee to the standing pose directory 

for leg in left_legs:
    standing_pose[f"{leg}_hip_joint"] = TARGET_ANGLES["L"]["hip_joint"] # this is adding the left hip joint into the standing pose directory 
    standing_pose[f"{leg}_thigh_joint"] = left_thigh # this adds left thight to the standing pose directory 
    standing_pose[f"{leg}_knee_joint"] = left_knee # this adds left knee to the standing pose directory 

for motor in motors.values():
    motor.setVelocity(motor.getMaxVelocity()) # this should set the moters volocity and make it moveing 

spider_node = robot.getSelf() if hasattr(robot, "getSelf") else None # this is setting up the spider node it is ment to chech if robot and get slef exsits

if spider_node is not None: # this is suposed to run the following commands if the spider node is not none
        translation_filed = spider_node.getField("translation") # this is suposed to define the colome type and array
        roatation_filed = spider_node.getField("rotation")# this is getting values out of the colum type to get a filed 
        start_translation = translation_filed.getSFVec3f() # this should recive the current 3D position of the spider 
        start_roatation = roatation_filed.getSFRotation() #this should fet the rotation of the robot 

def reset_robot(): # this function should reset the robot 
    if spider_node is not None:
        translation_filed.setSFVec3f(start_translation) # this should update the 3d position of the robot 
        roatation_filed.setSFRotation(start_roatation)# this will also update the robots 3d position
        spider_node.resetPhysics()# this should call all the objects such as velocity 

def get_frames(individual): #this function should get the frames for the robot 

    genes = individual.genes # this should get the indervidual geans 
    if isinstance(genes, tuple): # this checks wether the geans varible is stored and if not dose it 
        genes = genes[0]
    return genes

def clamp_to_limits(motor, angle):# i think this should set the limits 
    low = motor.getMinPosition() # this gets the minmum position that the moter can achive 
    high =  motor.getMaxPosition() # this should get the moters maximum position 

    if low == 0 and high == 0: # this is saying if the low and high = 0 it will retern angle.
        return angle

    return max(low, min(high, angle))#this is suposed to keep the angle between the low and high of the angle 

def apply_frame(frame): # this should apply the frames 
    for name, gene in zip(joint_order, frame): #  this loops throgh both lists and pareing each moter name 
        if name in motors:
            angle = standing_pose[name] + gene * gene_movement # this is determing the angle of the legs.
            motors[name].setPosition(clamp_to_limits(motors[name], angle)) # this is setting the position of the moters by useing the clamp_to_limits function

def go_to_standing(secounds=1.5):
     
    for name, angle in standing_pose.items(): # this telles every angle to go back to its starting angle 
         if name in motors:
             motors[name].setPosition(angle)

    for _ in range(int(secounds * 1000 / timestep)):# this telles the spider to run the simulation every 1.5 seconds 
        if robot.step(timestep) == -1:
            return False
    return True

def evaluate(individual): # this should evaluate the hights and distances and if it fell
    individual.genes = get_frames(individual)# this unwraps the genes and saves them back to the spider.

    individual.hights = [] # clears the spider before the test
    individual.distance = 0
    individual.fallen = False

    if not go_to_standing():# stands the spider up
        return False

    start = gps.getValues() # where the movement starts
    individual.start_distance = distance_from_target(start)
    fell = False

    for _ in range(cycles): # repeats the 12 frames 
        for frame in individual.genes: # goes through the 12 frames

            apply_frame(frame) # moves all 24 joints on the frames

            for _ in range(frame_steps):# this allows for the legs to actually move

                if robot.step(timestep) == -1:
                    return False

            z = gps.getValues()[2] # this reads the bodys hight

            individual.hights.append(z)

            if z < fall_hight: # this is supposed to make sure that the spider dose not fall over
                 fell = True
                 break

        if fell:
            break

    end = gps.getValues() # these reads the final position

    individual.distance = distance_from_target(end) # distance LEFT to the target (smaller = better)
    individual.fallen = fell # so the fall penelty in fitness_f actually works

    return True

# =========================================================
# NN HELPERS
# =========================================================

def best_recorded_gait(filename="good_data.json"):
    best = None
    try:
        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if best is None or rec["fitness"] > best["fitness"]:
                    best = rec
    except FileNotFoundError:
        return None

    if best is None:
        return None
    return best["genes"], best.get("ID", "?"), best["fitness"]

# this is used to save the GA records 
def all_recorded_gaits(filename="good_data.json"):
    gaits = []
    try:
        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    gaits.append(json.loads(line)["genes"])
                except (json.JSONDecodeError, KeyError):
                    continue
    except FileNotFoundError:
        pass
    return gaits

# this is takeing the base frames and takeing the frames from ga
def make_nn_input(frame, ga_frame):
    return np.concatenate([create_input(frame), np.array(ga_frame)])

# trains the NN
def train_nn(model, ga_gaits, target_genes, lr=0.01):
    samples = [(f, g[f], target_genes[f]) for g in ga_gaits for f in range(12)]
    epochs = max(100, 120000 // len(samples))

    for epoch in range(epochs):
        rd.shuffle(samples)
        total = 0
        for f, ga_frame, target in samples:
            target = np.array(target)
            predicted = model.forward(make_nn_input(f, ga_frame))
            total += calculate_loss(target, predicted)
            gradients = model.backward(target)
            model.update_weights(gradients, lr)
        if epoch % max(1, epochs // 10) == 0:
            print(f"NN epoch {epoch}/{epochs} | loss = {total / len(samples):.5f}")

# the GA's gait goes into the NN
def nn_to_frames(model, ga_genes):
    return [model.forward(make_nn_input(f, ga_genes[f])).tolist() for f in range(12)]


# plays a list of frames over and over
def play_forever(frames):
    reset_robot()
    go_to_standing()
    while True:
        for frame in frames:
            apply_frame(frame)
            for _ in range(frame_steps):
                if robot.step(timestep) == -1:
                    exit()




settings_menue()

overall_best = None  # this is the over all best spider 
best = None
population = []

if run_ga:

    
    for i in range(1, pop_count + 1):
        population.append(spider(1, i))

    pop_size = len(population) 

    for gen in range(generations):

        print("")
        print("==============================================")
        print(f"GENERATION {gen + 1}")
        print("==============================================")

        # evaluate the entier generation 
        for individual in population:

            reset_robot()

            if not evaluate(individual):
                exit()

            individual.fitness_f()

            print(
                f"{individual.id} | "
                f"distance left = {individual.distance:.3f} m | "
                f"fitness = {individual.fitness:.4f}"
            )

        best = max(population, key=lambda s: s.fitness)
        print(f"Best of this generation: {best.id} fitness = {best.fitness:.4f}")

        # the following code will save the ga output 
        best.record_in_with_high_fit(0)

        if overall_best is None or best.fitness > overall_best.fitness:
            overall_best = best

        fitness_history.append(add_record_fitness(population))
        fitness_best.append(best.fitness)

        if gen == generations - 1:
            break

        wins = []
        while len(wins) < pop_size:
            wins += make_tournament_backets(population, size)

        new_population = []
        group = 1

        while len(new_population) < pop_size and len(wins) >= 2:

            winner1 = rd.choice(wins)
            wins.remove(winner1)

            winner2 = rd.choice(wins)
            wins.remove(winner2)

            child1, child2 = make_child(winner1, winner2, group, mutation_rate, mutation_max_power)

            new_population += [child1, child2]
            group += 2

        population = new_population


record = best_recorded_gait()

if record is None:
    print("good_data.json is empty or missing - run once in 'GA + NN' mode first.")
    exit()

target_genes, target_id, target_fitness = record
ga_gaits = all_recorded_gaits()

print("")
print("==============================================")
print(f"TRAINING NN: {len(ga_gaits)} GA gaits in -> best gait {target_id} (fitness {target_fitness:.4f}) out")
print("==============================================")

nn_model = SpiderNN(n_inputs=26)
train_nn(nn_model, ga_gaits, target_genes)

nn_frames = nn_to_frames(nn_model, ga_gaits[-1])

record = best_recorded_gait()

if record is None:
    print("good_data.json is empty or missing - run once in 'GA + NN' mode first.")
    exit()

nn_spider = spider(0, 0, genes=nn_frames)
reset_robot()
if not evaluate(nn_spider):
    exit
nn_spider.fitness_f()

print("")
print(f"NN gait : fitness = {nn_spider.fitness:.4f} | distance left = {nn_spider.distance:.3f} m")
print(f"(good_data.json target had fitness = {target_fitness:.4f})")

if run_ga:
    av_fit_chart(fitness_history)
    best_fit_chart(fitness_best)
    display_fam_tree(fam_tree(population, best.id, max_generations=5))

print("")
print("==============================================")
print("REPLAYING NN GAIT")
print("==============================================")
play_forever(nn_frames)