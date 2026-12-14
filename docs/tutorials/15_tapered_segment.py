"""seg_taper_bar_urc_segment12: the tutorial 15_tapered_segment as a plain script. Run it in a folder holding seg_taper_bar_urc_segment12.yaml."""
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


show("seg_taper_bar_urc_segment12.yaml", head=40)
subprocess.run(["opensg", "seg_taper_bar_urc_segment12.yaml"], check=True)
print(open("seg_taper_bar_urc_segment12.out").read())
for f in sorted(os.listdir(".")):
    print(f, os.path.getsize(f))
