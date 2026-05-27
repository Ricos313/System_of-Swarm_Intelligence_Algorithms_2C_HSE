import math
import numpy
import random
from solution import solution

def get_cuckoos(nest, best, lb, ub, n, dim):
    tempnest = numpy.zeros((n, dim))
    tempnest = numpy.array(nest)
    beta = 3 / 2
    sigma = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)

    s = numpy.zeros(dim)
    for j in range(0, n):
        s = nest[j, :]
        u = numpy.random.randn(len(s)) * sigma
        v = numpy.random.randn(len(s))
        step = u / abs(v) ** (1 / beta)
        stepsize = 0.01 * (step * (s - best))
        s = s + stepsize * numpy.random.randn(len(s))
        for k in range(dim):
            tempnest[j, k] = numpy.clip(s[k], lb[k], ub[k])
    return tempnest

def get_best_nest(nest, newnest, fitness, n, dim, objf):
    tempnest = numpy.zeros((n, dim))
    tempnest = numpy.copy(nest)
    for j in range(0, n):
        fnew = objf(newnest[j, :])
        if fnew <= fitness[j]:
            fitness[j] = fnew
            tempnest[j, :] = newnest[j, :]
    fmin = min(fitness)
    K = numpy.argmin(fitness)
    bestlocal = tempnest[K, :]
    return fmin, bestlocal, tempnest, fitness

def empty_nests(nest, pa, n, dim):
    tempnest = numpy.zeros((n, dim))
    K = numpy.random.uniform(0, 1, (n, dim)) > pa
    stepsize = random.random() * (
        nest[numpy.random.permutation(n), :] - nest[numpy.random.permutation(n), :]
    )
    tempnest = nest + stepsize * K
    return tempnest

def CS(objf, lb, ub, dim, n, N_IterTotal):
    pa = 0.25
    nd = dim
    convergence = []
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim

    nest = numpy.zeros((n, dim))
    for i in range(dim):
        nest[:, i] = numpy.random.uniform(0, 1, n) * (ub[i] - lb[i]) + lb[i]

    new_nest = numpy.zeros((n, dim))
    new_nest = numpy.copy(nest)
    bestnest = [0] * dim
    fitness = numpy.zeros(n)
    fitness.fill(float("inf"))

    s = solution()

    fmin, bestnest, nest, fitness = get_best_nest(nest, new_nest, fitness, n, dim, objf)

    for iter in range(N_IterTotal):
        new_nest = get_cuckoos(nest, bestnest, lb, ub, n, dim)
        fnew, best, nest, fitness = get_best_nest(nest, new_nest, fitness, n, dim, objf)
        new_nest = empty_nests(new_nest, pa, n, dim)
        fnew, best, nest, fitness = get_best_nest(nest, new_nest, fitness, n, dim, objf)

        if fnew < fmin:
            fmin = fnew
            bestnest = best
        convergence.append(fmin)

    s.best = fmin
    s.bestIndividual = bestnest
    s.convergence = convergence
    return s