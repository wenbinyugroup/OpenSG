"""plate_layup_line5_r1: the tutorial 05_plate_refined_layup as a plain script. Run it in a folder holding plate_layup_line5_r1.yaml."""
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


show("plate_layup_line5_r1.yaml", head=40)
subprocess.run(["opensg", "plate_layup_line5_r1.yaml"], check=True)
print(open("plate_layup_line5_r1.out").read())
for f in sorted(os.listdir(".")):
    print(f, os.path.getsize(f))
