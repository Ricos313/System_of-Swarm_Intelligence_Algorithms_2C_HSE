import random
import numpy
import math
from solution import solution
import time

def SCA(objf, lb, ub, dim, SearchAgents_no, Max_iter):
    Dest_pos = numpy.zeros(dim)
    Dest_score = float("inf")

    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    Positions = numpy.zeros((SearchAgents_no, dim))
    for i in range(dim):
        Positions[:, i] = (
            numpy.random.uniform(0, 1, SearchAgents_no) * (ub[i] - lb[i]) + lb[i]
        )

    Convergence_curve = numpy.zeros(Max_iter)
    s = solution()

    for l in range(Max_iter):
        for i in range(SearchAgents_no):
            for j in range(dim):
                Positions[i, j] = numpy.clip(Positions[i, j], lb[j], ub[j])
            fitness = objf(Positions[i, :])
            if fitness < Dest_score:
                Dest_score = fitness
                Dest_pos = Positions[i, :].copy()

        a = 2
        r1 = a - l * (a / Max_iter)   # <-- исправлено: было Max_iteration

        for i in range(SearchAgents_no):
            for j in range(dim):
                r2 = (2 * numpy.pi) * random.random()
                r3 = 2 * random.random()
                r4 = random.random()
                if r4 < 0.5:
                    Positions[i, j] = Positions[i, j] + (
                        r1 * numpy.sin(r2) * abs(r3 * Dest_pos[j] - Positions[i, j])
                    )
                else:
                    Positions[i, j] = Positions[i, j] + (
                        r1 * numpy.cos(r2) * abs(r3 * Dest_pos[j] - Positions[i, j])
                    )

        Convergence_curve[l] = Dest_score

    s.best = Dest_score
    s.bestIndividual = Dest_pos
    s.convergence = Convergence_curve
    return s