"""Unidirectional composite: the tutorial as a plain script. Run it in a folder holding ud_composite.yaml and ud_composite_loads.txt."""
import subprocess

subprocess.run(["opensg", "ud_composite.yaml"], check=True)
print(open("ud_composite.out").read())
subprocess.run(["opensg", "ud_composite.yaml", "D"], check=True)
