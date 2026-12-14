"""plate_void_quad4_2d: the tutorial 12_void as a plain script. Run it in a folder holding plate_void_quad4_2d.yaml."""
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


show("plate_void_quad4_2d.yaml", head=40)
subprocess.run(["opensg", "plate_void_quad4_2d.yaml"], check=True)
print(open("plate_void_quad4_2d.out").read())
for f in sorted(os.listdir(".")):
    print(f, os.path.getsize(f))
