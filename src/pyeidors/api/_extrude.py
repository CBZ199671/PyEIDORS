"""Create conforming tetrahedra from an extruded triangle mesh."""

import numpy as np


def extrude(nodes, cells, z):
    """Split each prism on consistent diagonals and orient each tetrahedron."""
    count = len(nodes)
    xyz = np.column_stack((np.tile(nodes, (len(z), 1)), np.repeat(z, count)))
    base = np.sort(cells, axis=1)
    prism = np.column_stack((base, base + count))
    # Every vertical face uses the diagonal from the smaller bottom node
    # to the larger top node, independent of the opposite triangle vertex.
    topology = prism[:, [[0, 1, 2, 5], [0, 1, 4, 5], [0, 3, 4, 5]]].reshape(-1, 4)
    tet = np.vstack([topology + i * count for i in range(len(z) - 1)]).astype("<i4")
    corners = xyz[tet]
    sign = np.linalg.det(corners[:, 1:] - corners[:, :1])
    if np.any(sign == 0):
        raise ValueError("Degenerate tetrahedron")
    flip = sign < 0
    tet[flip, :2] = tet[flip, :2][:, ::-1]
    return xyz, tet
