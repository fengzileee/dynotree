#!/usr/bin/env python3
import numpy as np
import pydynotree as dynotree

tree = dynotree.TreeR3SO3()
tree.init_tree()
print("ahaha")
tree.addPoint(np.array([0.1, 0.11, -0.1, 0.0, 0, 0, 1.0]), 0, True)
print("aha")
tree.addPoint(np.array([0.11, 0.11, -0.1, 0.0, 0, 0, 1.0]), 1, True)
tree.addPoint(np.array([0.1, 0.1, -0.09, 0.0, 0, 0, 1.0]), 2, True)
tree.addPoint(np.array([0.1, 0.12, -0.1, 0.0, 0, 0, 1.0]), 3, True)
tree.addPoint(np.array([0.11, 0.1, -0.1, 0.0, 0, 0, 1.0]), 4, True)


p = np.array([0.1, 0.1, -0.1, 0.0, 0, 0, 1.0])

ret = tree.searchKnn(p, 5)
res = [(p.id, p.distance) for p in ret]
print(res)

ret = tree.search(p)
print(ret.id, ret.distance)

ret = tree.searchBall(p, 0.011)
res = [(p.id, p.distance) for p in ret]
print(res)
