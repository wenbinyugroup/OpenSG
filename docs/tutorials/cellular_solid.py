"""Cellular solid: the tutorial as a plain script. Run it in a folder holding cellular_solid.yaml."""
import subprocess

subprocess.run(["opensg", "cellular_solid.yaml"], check=True)
print(open("cellular_solid.out").read())
