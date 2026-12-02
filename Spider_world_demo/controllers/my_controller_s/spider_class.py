import random as rd
import json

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

        self.collisions = 0
        
        self.mother = parent1
        self.father = parent2
        
        self.genes = self.new_or_given(genes)
                        
                
        #for fitness evaluation
        self.hights  = []
        self.distance = 0
        self.starting_z = 0.3
        self.start_distance = 1.0
        self.fallen = False
        self.total_frames = 1


                
        self.fitness = 0
    
    def left_side(self,frame):
        frame.append(rd.uniform(-0.6, 0.2))
        frame.append(rd.uniform(-0.4, 0.4))
        frame.append(rd.uniform(-0.4, 0.4))
        return frame
        
    def right_side(self,frame):
        frame.append(rd.uniform(-0.2, 0.6))
        frame.append(rd.uniform(-0.4, 0.4))
        frame.append(rd.uniform(-0.4, 0.4))
        return frame
    
    
#creates angles values at random 
    def randam_rads(self):
        frame = []
        for _ in range (4):
            self.right_side(frame)
        for _ in range (4):
            self.left_side(frame)
        return frame

#determinds if there are now genes and need to make new ones
#or if it can just return the already made genes
#when making a new one to start for now the spiders genes are 12 frames that will be 
#cycled 25 times 
#note: if this does not work the first thing you can do is make it the full 300 
#could be slower but could make a big change
    def new_or_given(self,genes):
        
        if genes == None:
            frames = 300
            #should give x amount of frames 
            #so the list is 2D:
            # [[0.9,0.8,-0.6,....0.5],[0.6,.....],.....]
            # [300 x [24 x numbers]]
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
    def fitness_f(self,fall_alowed,inprovement_progress,inprovement_height,fall_penelty):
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

        survival = len(self.hights) / max(1, self.total_frames)
    
        #gets the fitness then give penelty for falling
        score = (inprovement_progress * progress + inprovement_height * hight_score * survival + 1.0 * survival)
        
        # each leg touching makes it have less score
        collision_score = 1.0 / (1.0 + 0.2 * self.collisions)
        score *= collision_score
        
        if self.fallen:
         score *= fall_penelty
    
        self.fitness = score
    
    
    def weight_find(self,max_fitness):
        return (self.fitness/max_fitness) 
    
    #record the genes for the NN training if fitness is good enough
    def record_in_with_high_fit(self, fresh_hold, max, filename="good_data.json"):
        if self.fitness >= fresh_hold:
            train_data = []
            
            weight = self.weight_find(max)
            for x in range (0,300):
                train_data.append(
                    {
                        "input" : x/300,
                        "genes" : self.genes[x],
                        "weight" : weight
                    }
                )
                
            with open(filename, "a", encoding="utf-8") as f:
                f.write(json.dumps(train_data) + "\n")
