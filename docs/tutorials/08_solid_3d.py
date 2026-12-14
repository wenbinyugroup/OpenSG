"""solid_cube_bilayer_tet10: the tutorial 08_solid_3d as a plain script. Run it in a folder holding solid_cube_bilayer_tet10.yaml and solid_cube_bilayer_tet10_loads.txt."""
import os
import subprocess

def show(path, head=40, tail=0):
    """Prints the first head lines and the last tail lines of a text file."""
    lines = open(path).read().splitlines()
    if len(lines) <= head + tail + 1:
        print("\n".join(lines))
    else:
        print("\n".join(lines[:head] + ["... (%d lines not shown) ..." % (len(lines) - head - tail)]
                        + (lines[-tail:] if tail else [])))


show("solid_cube_bilayer_tet10.yaml", head=40)
subprocess.run(["opensg", "solid_cube_bilayer_tet10.yaml"], check=True)
print(open("solid_cube_bilayer_tet10.out").read())
for f in sorted(os.listdir(".")):
    print(f, os.path.getsize(f))
