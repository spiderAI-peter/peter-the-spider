import math
import random as rd
import json
import numpy as np
from controller import Supervisor

from spider_class import spider
from NN import SpiderNN, train_network, calculate_loss
from make_charts import av_fit_chart, best_fit_chart, best_fit_chart, loss_chart, display_fam_tree
from record_code import fam_tree, add_record_fitness
from menu_buttons import settings_menu

# =========================================================
# INITIALISE ROBOT
# =========================================================

robot = Supervisor()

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
#fitness default functions
target_x_y_cords = [5.0,0.0]
hight_z_cords = 2
fall_alowed = 0.05
inprovement_progress = 10.0
inprovement_height = 2.0
fall_penelty = 0.5

def distance_from_target(pos):
    flat = [i for i in range(3) if i != hight_z_cords]
    return math.sqrt(sum((pos[i] - t) ** 2 for i, t in zip(flat, target_x_y_cords)))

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





fitness_history = []
fitness_best = []
lost_progress = []

mutation_rate = 1 #%10
mutation_max_power = 0.2

pop_count =24 
run_ga = True
size = 2
fresh_hold = 9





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
cycles = 2 #  this is defining the number of cycles the frames should go thorgh 

generations = 5
fall_hight = 0.22 #this will define if the spider has fallen over
gene_velocity = 1.5

joint_swing = {
    "hip_joint": 1,
    "thigh_joint": 1,
    "knee_joint": 1,
}

frame_steps = max(1, int(frame_time * 1000 / timestep)) # this should determin the number of steps that the spider takes per frame 

joint_types = ["hip_joint","thigh_joint","knee_joint"] # this is defining the types of joints 

joint_order = [f"{leg}_{joint}" for leg in all_legs for joint in joint_types] 
# this is deffining if the legs and joint are in joint types and in all legs 

standing_pose = {} # this is makeing an empty directory for the standing pose 

for leg in right_legs:
    standing_pose[f"{leg}_hip_joint"] = TARGET_ANGLES["R"]["hip_joint"] 
    # this is adding the right hip joint into the standing pose directory 
    standing_pose[f"{leg}_thigh_joint"] = right_thigh 
    # this adds right thight to the standing pose directory 
    standing_pose[f"{leg}_knee_joint"] = right_knee 
    # this adds right knee to the standing pose directory 

for leg in left_legs:
    standing_pose[f"{leg}_hip_joint"] = TARGET_ANGLES["L"]["hip_joint"] 
    # this is adding the left hip joint into the standing pose directory 
    standing_pose[f"{leg}_thigh_joint"] = left_thigh 
    # this adds left thight to the standing pose directory 
    standing_pose[f"{leg}_knee_joint"] = left_knee # this adds left knee to the standing pose directory 

for motor in motors.values():
    motor.setVelocity(motor.getMaxVelocity()) # this should set the moters volocity and make it moveing 

spider_node = robot.getSelf() # this should check if you in supervisor mode or not

spider_node.enableContactPointsTracking(timestep, True)

if spider_node is None:
    print("ERROR not a superviser change supervisor to true")
    exit()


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
            motor = motors[name]

            joint_type = name.split("_", 1)[1]
            target = standing_pose[name] + gene  * joint_swing[joint_type]

            motor.setVelocity(motor.getMaxVelocity())
            motor.setPosition(clamp_to_limits(motor, target))

           

def go_to_standing(secounds=1.5):
     
    for name, angle in standing_pose.items(): # this telles every angle to go back to its starting angle 
         if name in motors:
             motors[name].setVelocity(motors[name].getMaxVelocity())
             motors[name].setPosition(angle)

    for _ in range(int(secounds * 1000 / timestep)):# this telles the spider to run the simulation every 1.5 seconds 
        if robot.step(timestep) == -1:
            return False
    return True

collision_min_height = 0.04 

def legs_colliding():
    for cp in spider_node.getContactPoints(True):
        if cp.point[2] > collision_min_height:
            return True
    return False

def evaluate(individual): # this should evaluate the hights and distances and if it fell
    individual.genes = get_frames(individual)# this unwraps the genes and saves them back to the spider.

    individual.hights = [] # clears the spider before the test
    individual.distance = 0
    individual.fallen = False
    individual.collisions = 0
    was_colliding = False
    individual.total_frames = cycles * len(individual.genes)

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

                now_colliding = legs_colliding()
                if now_colliding and not was_colliding:
                    individual.collisions += 1
                was_colliding = now_colliding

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


nn_harmonics = 16

def time_features(t, harmonics=nn_harmonics):
    features = [t]
    for k in range(1, harmonics + 1):
        features.append(math.sin(2 * math.pi * k * t))
        features.append(math.cos(2 * math.pi * k * t))
    return features

nn_inputs = len(time_features(0.0)) 


def all_recorded_gaits(filename="good_data.json"):
    training_data = []

    try:
        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                recorded_spider = json.loads(line)

                for frame in recorded_spider:
                    training_data.append({
                        "inputs": time_features(frame["input"]),
                        "target": frame["genes"],
                        "weight": frame["weight"]
                    })

    except FileNotFoundError:
        return []

    return training_data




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




pop_count, size, generations, run_ga =settings_menu()

overall_best = None  # this is the over all best spider 
best = None
population = []

if run_ga:

    
    open("good_data.json", "w", encoding="utf-8").close()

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

            individual.fitness_f(fall_alowed, inprovement_progress, inprovement_height, fall_penelty)

            print(
                f"{individual.id} | "
                f"distance left = {individual.distance:.3f} m | "
                f"collisions = {individual.collisions} | "
                f"fitness = {individual.fitness:.4f}"
            )

        best = max(population, key=lambda s: s.fitness)
        print(f"Best of this generation: {best.id} fitness = {best.fitness:.4f}")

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

    # save ONE gait (the overall best) for the NN to learn from
    if overall_best is not None and overall_best.fitness > 0:
        overall_best.record_in_with_high_fit(0, overall_best.fitness)



# =========================================================
# NN TRAINING + SIM
# =========================================================
def simulate_nn(model):
    frames = [model.forward(time_features(i / 300)) for i in range(300)]

    nn_spider =  spider(0,0, genes=frames)

    reset_robot()
    if not evaluate(nn_spider):
        exit()

    nn_spider.fitness_f(fall_alowed, inprovement_progress, inprovement_height, fall_penelty)

    print(
            f"   SIM of NN output | "
            f"distance left = {nn_spider.distance:.3f} m | "
            f"collisions = {nn_spider.collisions} | "
            f"fitness = {nn_spider.fitness:.4f}"
        )
    
    return frames, nn_spider.fitness

# same as NN.train_network, but runs the NN in the sim every `sim_every` epochs
# and keeps the best gait it has seen
def train_network(model, training_data, epochs, learning_rate, sim_every=0, loss_log=None):
    best_frames = None
    best_fitness = -1.0
    total_loss = 0

    for epoch in range(1, epochs + 1):
        total_loss = 0

        order = list(range(len(training_data)))
        rd.shuffle(order)

        for i in order:
            inputs = training_data[i]["inputs"]
            actual = training_data[i]["target"]
            weight = training_data[i]["weight"]

            # Forward propagation
            predicted = model.forward(inputs)

            # Weighted loss
            loss = calculate_loss(actual, predicted, weight)
            total_loss += loss

            gradients = model.backward(actual, weight)
            model.update_weights(gradients, learning_rate)

        average = total_loss / len(training_data)
        if loss_log is not None:
            loss_log.append(average)

        print(f"epoch {epoch}/{epochs} | loss = {average:.5f}")

        # sim the NN output while it trains
        if sim_every and epoch % sim_every == 0:
            frames, fitness = simulate_nn(model)
            if fitness > best_fitness:
                best_fitness = fitness
                best_frames = frames

    return total_loss, best_frames, best_fitness


training_data = all_recorded_gaits()

if len(training_data) == 0:
    print("good_data.json is empty - run the GA first")
    exit()

nn_model = SpiderNN(n_inputs=nn_inputs)

epochs = 100
learning_rate = 0.01      # 0.001 was too slow for the network to learn anything
sim_every = 20            # run the NN in the sim every 20 epochs (0 = never)

lost_progress.clear()

total_loss, best_frames, best_fitness = train_network(
    nn_model, training_data, epochs, learning_rate,
    sim_every=sim_every, loss_log=lost_progress
)

print(f"NN training complete | loss = {total_loss / len(training_data):.5f}")

# final sim of the finished network
final_frames, final_fitness = simulate_nn(nn_model)
if best_frames is None or final_fitness >= best_fitness:
    best_frames = final_frames

# charts first (they block until closed), then loop the best NN gait forever
if run_ga:
    av_fit_chart(fitness_history)
    best_fit_chart(fitness_best)
loss_chart(lost_progress)
if run_ga:
    display_fam_tree(fam_tree(population, best.id, max_generations=5))

play_forever(best_frames)