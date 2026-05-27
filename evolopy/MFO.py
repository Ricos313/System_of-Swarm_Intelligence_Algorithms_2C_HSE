import random
import numpy
import math
from solution import solution
import time

def MFO(objf, lb, ub, dim, N, Max_iteration):
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    Moth_pos = numpy.zeros((N, dim))
    for i in range(dim):
        Moth_pos[:, i] = numpy.random.uniform(0, 1, N) * (ub[i] - lb[i]) + lb[i]
    Moth_fitness = numpy.full(N, float("inf"))

    Convergence_curve = numpy.zeros(Max_iteration)

    sorted_population = numpy.copy(Moth_pos)
    fitness_sorted = numpy.zeros(N)
    best_flames = numpy.copy(Moth_pos)
    best_flame_fitness = numpy.zeros(N)

    double_population = numpy.zeros((2 * N, dim))
    double_fitness = numpy.zeros(2 * N)
    double_sorted_population = numpy.zeros((2 * N, dim))
    double_fitness_sorted = numpy.zeros(2 * N)

    previous_population = numpy.zeros((N, dim))
    previous_fitness = numpy.zeros(N)

    s = solution()
    Iteration = 1

    while Iteration < Max_iteration:
        Flame_no = round(N - Iteration * ((N - 1) / Max_iteration))

        for i in range(N):
            for j in range(dim):
                Moth_pos[i, j] = numpy.clip(Moth_pos[i, j], lb[j], ub[j])
            Moth_fitness[i] = objf(Moth_pos[i, :])

        if Iteration == 1:
            fitness_sorted = numpy.sort(Moth_fitness)
            I = numpy.argsort(Moth_fitness)
            sorted_population = Moth_pos[I, :]
            best_flames = sorted_population
            best_flame_fitness = fitness_sorted
        else:
            double_population = numpy.concatenate((previous_population, best_flames), axis=0)
            double_fitness = numpy.concatenate((previous_fitness, best_flame_fitness), axis=0)
            double_fitness_sorted = numpy.sort(double_fitness)
            I2 = numpy.argsort(double_fitness)
            for newindex in range(2 * N):
                double_sorted_population[newindex, :] = double_population[I2[newindex], :]
            fitness_sorted = double_fitness_sorted[0:N]
            sorted_population = double_sorted_population[0:N, :]
            best_flames = sorted_population
            best_flame_fitness = fitness_sorted

        Best_flame_score = fitness_sorted[0]
        Best_flame_pos = sorted_population[0, :].copy()

        previous_population = Moth_pos.copy()
        previous_fitness = Moth_fitness.copy()

        a = -1 + Iteration * ((-1) / Max_iteration)

        for i in range(N):
            for j in range(dim):
                if i <= Flame_no:
                    distance_to_flame = abs(sorted_population[i, j] - Moth_pos[i, j])
                    b = 1
                    t = (a - 1) * random.random() + 1
                    Moth_pos[i, j] = (
                        distance_to_flame * math.exp(b * t) * math.cos(t * 2 * math.pi)
                        + sorted_population[i, j]
                    )
                else:
                    distance_to_flame = abs(sorted_population[i, j] - Moth_pos[i, j])
                    b = 1
                    t = (a - 1) * random.random() + 1
                    Moth_pos[i, j] = (
                        distance_to_flame * math.exp(b * t) * math.cos(t * 2 * math.pi)
                        + sorted_population[Flame_no, j]
                    )

        Convergence_curve[Iteration] = Best_flame_score
        Iteration += 1

    s.best = Best_flame_score
    s.bestIndividual = Best_flame_pos
    s.convergence = Convergence_curve
    return s