def add_record_fitness(population):
    total = 0
    for ind in population:
       # Adds fitness to the running total
       total += ind.fitness
    # Gets average fitness for the population - one value
    # to represent the overall performance of the population
    return total/len(population)

def find_individual(population,id):
    # Converts the split ID into an integer 
    # Numeric part of the ID can be compared independently
    find = int(id.rsplit("R", 1)[1])
    for individual in population:
        if int(individual.id.rsplit("R", 1)[1]) == find:
            return individual
    return None

def fam_tree(population, id, max_generations=3):
    start = find_individual(population, id)

    # Prevents the family tree function from trying to process an invalid individual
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