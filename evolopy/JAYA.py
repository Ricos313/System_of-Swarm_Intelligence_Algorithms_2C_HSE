import random
import numpy
import math
from solution import solution
import time

def JAYA(objf, lb, ub, dim, SearchAgents_no, Max_iter):
    Best_pos = numpy.zeros(dim)
    Best_score = float("inf")

    Worst_pos = numpy.zeros(dim)
    Worst_score = float(0)

    fitness_matrix = numpy.zeros(SearchAgents_no)

    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    Positions = numpy.zeros((SearchAgents_no, dim))
    for i in range(dim):
        Positions[:, i] = (
            numpy.random.uniform(0, 1, SearchAgents_no) * (ub[i] - lb[i]) + lb[i]
        )

    for i in range(SearchAgents_no):
        for j in range(dim):
            Positions[i, j] = numpy.clip(Positions[i, j], lb[j], ub[j])
        fitness = objf(Positions[i])
        fitness_matrix[i] = fitness
        if fitness < Best_score:
            Best_score = fitness
            Best_pos = Positions[i].copy()
        if fitness > Worst_score:
            Worst_score = fitness
            Worst_pos = Positions[i].copy()

    Convergence_curve = numpy.zeros(Max_iter)
    s = solution()

    for l in range(Max_iter):
        for i in range(SearchAgents_no):
            New_Position = numpy.zeros(dim)
            for j in range(dim):
                r1 = random.random()
                r2 = random.random()
                New_Position[j] = (
                    Positions[i, j]
                    + r1 * (Best_pos[j] - abs(Positions[i, j]))
                    - r2 * (Worst_pos[j] - abs(Positions[i, j]))
                )
                if New_Position[j] > ub[j]:
                    New_Position[j] = ub[j]
                if New_Position[j] < lb[j]:
                    New_Position[j] = lb[j]

            new_fitness = objf(New_Position)
            current_fit = fitness_matrix[i]
            if new_fitness < current_fit:
                Positions[i] = New_Position
                fitness_matrix[i] = new_fitness

        for i in range(SearchAgents_no):
            if fitness_matrix[i] < Best_score:
                Best_score = fitness_matrix[i]
                Best_pos = Positions[i, :].copy()
            if fitness_matrix[i] > Worst_score:
                Worst_score = fitness_matrix[i]
                Worst_pos = Positions[i, :].copy()

        Convergence_curve[l] = Best_score

    s.best = Best_score
    s.bestIndividual = Best_pos
    s.convergence = Convergence_curve
    return s