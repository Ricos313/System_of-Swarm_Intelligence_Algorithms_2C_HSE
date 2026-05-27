import random
import numpy
from solution import solution

def DE(objf, lb, ub, dim, PopSize, iters):
    mutation_factor = 0.5
    crossover_ratio = 0.7
    stopping_func = None

    if not isinstance(lb, list):
        lb = [lb] * dim
        ub = [ub] * dim

    s = solution()
    s.best = float("inf")

    population = []
    population_fitness = numpy.array([float("inf") for _ in range(PopSize)])

    for p in range(PopSize):
        sol = [random.uniform(lb[d], ub[d]) for d in range(dim)]
        population.append(sol)
    population = numpy.array(population)

    for i in range(PopSize):
        fitness = objf(population[i, :])
        population_fitness[i] = fitness
        if fitness < s.best:
            s.best = fitness
            s.leader_solution = population[i, :].copy()

    convergence_curve = numpy.zeros(iters)
    t = 0
    while t < iters:
        if stopping_func is not None and stopping_func(s.best, s.leader_solution, t):
            break

        for i in range(PopSize):
            ids_except_current = [_ for _ in range(PopSize) if _ != i]
            id_1, id_2, id_3 = random.sample(ids_except_current, 3)

            mutant_sol = numpy.zeros(dim)
            for d in range(dim):
                d_val = population[id_1, d] + mutation_factor * (population[id_2, d] - population[id_3, d])
                if random.uniform(0, 1) > crossover_ratio:
                    d_val = population[i, d]
                mutant_sol[d] = d_val

            mutant_sol = numpy.clip(mutant_sol, lb, ub)
            mutant_fitness = objf(mutant_sol)

            if mutant_fitness < population_fitness[i]:
                population[i, :] = mutant_sol
                population_fitness[i] = mutant_fitness
                if mutant_fitness < s.best:
                    s.best = mutant_fitness
                    s.leader_solution = mutant_sol.copy()

        convergence_curve[t] = s.best
        t += 1

    s.bestIndividual = s.leader_solution
    s.convergence = convergence_curve
    return s