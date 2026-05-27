import math
import numpy
import random
from solution import solution

def BAT(objf, lb, ub, dim, N, Max_iteration):
    n = N
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    A = 0.5
    r = 0.5
    Qmin = 0
    Qmax = 2

    Q = numpy.zeros(n)
    v = numpy.zeros((n, dim))
    Convergence_curve = []

    Sol = numpy.zeros((n, dim))
    for i in range(dim):
        Sol[:, i] = numpy.random.rand(n) * (ub[i] - lb[i]) + lb[i]

    S = numpy.zeros((n, dim))
    S = numpy.copy(Sol)
    Fitness = numpy.zeros(n)

    s = solution()

    for i in range(n):
        Fitness[i] = objf(Sol[i, :])

    I = numpy.argmin(Fitness)
    best = Sol[I, :].copy()
    fmin = Fitness[I]

    for t in range(Max_iteration):
        for i in range(n):
            Q[i] = Qmin + (Qmin - Qmax) * random.random()
            v[i, :] = v[i, :] + (Sol[i, :] - best) * Q[i]
            S[i, :] = Sol[i, :] + v[i, :]

            for j in range(dim):
                Sol[i, j] = numpy.clip(Sol[i, j], lb[j], ub[j])

            if random.random() > r:
                S[i, :] = best + 0.001 * numpy.random.randn(dim)

            Fnew = objf(S[i, :])

            if (Fnew <= Fitness[i]) and (random.random() < A):
                Sol[i, :] = numpy.copy(S[i, :])
                Fitness[i] = Fnew

            if Fnew <= fmin:
                best = numpy.copy(S[i, :])
                fmin = Fnew

        Convergence_curve.append(fmin)

    s.best = fmin
    s.bestIndividual = best
    s.convergence = Convergence_curve
    return s