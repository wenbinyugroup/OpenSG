"""solid_udcomp_frames_tri3: the tutorial 09_solid_element_frames as a plain script. Run it in a folder holding solid_udcomp_frames_tri3.yaml and solid_udcomp_frames_tri3_loads.txt."""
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


show("solid_udcomp_frames_tri3.yaml", head=40)
subprocess.run(["opensg", "solid_udcomp_frames_tri3.yaml"], check=True)
print(open("solid_udcomp_frames_tri3.out").read())
for f in sorted(os.listdir(".")):
    print(f, os.path.getsize(f))
