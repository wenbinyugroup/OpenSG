"""Tapered blade segment: the tutorial as a plain script. Run it in a folder holding tapered_segment.yaml."""
import subprocess

subprocess.run(["opensg", "tapered_segment.yaml"], check=True)
print(open("tapered_segment.out").read())
