#!/usr/bin/env python3


import numpy as np
import pydynotree as dynotree

tree = dynotree.TreeR3SO3()
tree.init_tree()
tree.addPoint(np.array([0.1, 0.11, -0.1, 0.0, 0, 0, 1.0]), int(0), True)
tree.addPoint(np.array([0.11, 0.11, -0.1, 0.0, 0, 0, 1.0]), int(1), True)
tree.addPoint(np.array([0.1, 0.1, -0.09, 0.0, 0, 0, 1.0]), int(2), True)
tree.addPoint(np.array([0.1, 0.12, -0.1, 0.0, 0, 0, 1.0]), int(3), True)
tree.addPoint(np.array([0.11, 0.1, -0.1, 0.0, 0, 0, 1.0]), int(4), True)


p = np.array([0.1, 0.1, -0.1, 0.0, 0, 0, 1.0])

ret = tree.searchKnn(p, 5)
res = [(p.id, p.distance) for p in ret]

print(res)
