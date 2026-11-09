import numpy as np
from sim import BOUNDARY, trace

shooter = np.array([0.2, 0.5])
enemy   = np.array([0.8, 0.5])

# Fire right (angle 0): straight at the enemy -> hit with 0 bounces
print(trace(BOUNDARY, shooter, np.array([0.0]), enemy, max_bounces=0)[:2])

# Fire left (angle pi): away from the enemy, 0 bounces allowed -> miss
print(trace(BOUNDARY, shooter, np.array([np.pi]), enemy, max_bounces=0)[:2])

# Same shot, 1 bounce allowed: off the left wall and back -> hit after 1 bounce
hit, hb, pts, n = trace(BOUNDARY, shooter, np.array([np.pi]), enemy, max_bounces=1)
print(hit, hb, "bounce point:", pts[0, 1])