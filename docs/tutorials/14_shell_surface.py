"""surface_schwarz_p: the tutorial 14_shell_surface as a plain script. Run it in a folder holding surface_schwarz_p.yaml."""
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


show("surface_schwarz_p.yaml", head=40)
subprocess.run(["opensg", "surface_schwarz_p.yaml"], check=True)
print(open("surface_schwarz_p.out").read())
for f in sorted(os.listdir(".")):
    print(f, os.path.getsize(f))
