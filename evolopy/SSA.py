import random
import numpy
import math
from solution import solution
import time

def SSA(objf, lb, ub, dim, N, Max_iteration):
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    SalpPositions = numpy.zeros((N, dim))
    for i in range(dim):
        SalpPositions[:, i] = numpy.random.uniform(0, 1, N) * (ub[i] - lb[i]) + lb[i]
    SalpFitness = numpy.full(N, float("inf"))

    FoodPosition = numpy.zeros(dim)
    FoodFitness = float("inf")

    Convergence_curve = numpy.zeros(Max_iteration)
    s = solution()

    for i in range(N):
        SalpFitness[i] = objf(SalpPositions[i, :])

    sorted_salps_fitness = numpy.sort(SalpFitness)
    I = numpy.argsort(SalpFitness)
    Sorted_salps = SalpPositions[I, :]
    FoodPosition = Sorted_salps[0, :].copy()
    FoodFitness = sorted_salps_fitness[0]

    Iteration = 1
    while Iteration < Max_iteration:
        c1 = 2 * math.exp(-((4 * Iteration / Max_iteration) ** 2))

        SalpPositions = numpy.transpose(SalpPositions)
        for i in range(N):
            if i < N / 2:
                for j in range(dim):
                    c2 = random.random()
                    c3 = random.random()
                    if c3 < 0.5:
                        SalpPositions[j, i] = FoodPosition[j] + c1 * ((ub[j] - lb[j]) * c2 + lb[j])
                    else:
                        SalpPositions[j, i] = FoodPosition[j] - c1 * ((ub[j] - lb[j]) * c2 + lb[j])
            else:
                SalpPositions[:, i] = (SalpPositions[:, i - 1] + SalpPositions[:, i]) / 2

        SalpPositions = numpy.transpose(SalpPositions)

        for i in range(N):
            for j in range(dim):
                SalpPositions[i, j] = numpy.clip(SalpPositions[i, j], lb[j], ub[j])
            SalpFitness[i] = objf(SalpPositions[i, :])
            if SalpFitness[i] < FoodFitness:
                FoodPosition = SalpPositions[i, :].copy()
                FoodFitness = SalpFitness[i]

        Convergence_curve[Iteration] = FoodFitness
        Iteration += 1

    s.best = FoodFitness
    s.bestIndividual = FoodPosition
    s.convergence = Convergence_curve
    return s