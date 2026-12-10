"""Write arena_3x3.pgm/.yaml: the mock world for SLAM tests (#203, DEC-021).

A 3 × 3 m inner floor with 2 cm cardboard walls that are a little uneven, like the real build:
the right wall stands 2 cm out and the top wall slopes up by 3 cm over its length. The floor starts at
(0.5, 0.5) in the world; the mock robot starts at (1.5, 1.5). Boxes (8 cm) are below the LiDAR plane, so
the world holds walls only. Run from this folder: python3 make_arena_3x3.py
"""
import numpy as np

RES, MARGIN, SIZE, WALL = 0.025, 0.5, 3.0, 0.02
W = H = int(round((SIZE + 2 * MARGIN) / RES))
x = MARGIN + 0.0  # floor x0, y0
img = np.full((H, W), 205, np.uint8)            # unknown outside


def to_rc(px, py):
    return H - 1 - np.floor(py / RES).astype(int), np.floor(px / RES).astype(int)


xs = (np.arange(W) + 0.5) * RES
ys = (np.arange(H) + 0.5) * RES
X, Y = np.meshgrid(xs, ys[::-1])
x0, y0 = MARGIN, MARGIN
x1 = MARGIN + SIZE + 0.02                        # right wall 2 cm out
top = MARGIN + SIZE + 0.03 * (X - x0) / SIZE     # top wall slopes up by 3 cm
inside = (X > x0) & (X < x1) & (Y > y0) & (Y < top)
img[inside] = 254                                 # free
wall = ((np.abs(X - (x0 - WALL / 2)) <= WALL / 2 + RES / 2) | (np.abs(X - (x1 + WALL / 2)) <= WALL / 2 + RES / 2)) & (Y >= y0 - WALL) & (Y <= top + WALL)
wall |= ((np.abs(Y - (y0 - WALL / 2)) <= WALL / 2 + RES / 2) | (np.abs(Y - (top + WALL / 2)) <= WALL / 2 + RES / 2)) & (X >= x0 - WALL) & (X <= x1 + WALL)
img[wall] = 0
with open("arena_3x3.pgm", "wb") as f:
    f.write(f"P5\n# numbat mock world (#203)\n{W} {H}\n255\n".encode())
    f.write(img.tobytes())
with open("arena_3x3.yaml", "w", newline="\n") as f:
    f.write("image: arena_3x3.pgm\nmode: trinary\nresolution: 0.025\norigin: [0.0, 0.0, 0.0]\nnegate: 0\n"
            "occupied_thresh: 0.65\nfree_thresh: 0.25\n")
print(W, H, int(wall.sum()), "wall cells")
