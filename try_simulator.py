import numpy as np
from sim import grid_arena, random_angle_arena, sample_free_point

rng = np.random.default_rng(0)
walls = grid_arena(rng)
print("grid arena walls:", len(walls))
print(walls[:6])                      # first 4 rows are the boundary
s = sample_free_point(rng, walls)
e = sample_free_point(rng, walls, avoid=s)
print("shooter:", s, " enemy:", e)

walls2 = random_angle_arena(rng, 6)
print("random-angle arena walls:", len(walls2))