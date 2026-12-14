"""thermal_solid_two_phase_hex8: the tutorial 10_thermal_cte as a plain script. Run it in a folder holding thermal_solid_two_phase_hex8.yaml."""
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


show("thermal_solid_two_phase_hex8.yaml", head=40)
subprocess.run(["opensg", "thermal_solid_two_phase_hex8.yaml"], check=True)
print(open("thermal_solid_two_phase_hex8.out").read())
for f in sorted(os.listdir(".")):
    print(f, os.path.getsize(f))
