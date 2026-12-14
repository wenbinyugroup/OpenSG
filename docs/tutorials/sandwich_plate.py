"""Sandwich plate: the tutorial as a plain script. Run it in a folder holding sandwich_plate.yaml and sandwich_plate_loads.txt."""
import subprocess

subprocess.run(["opensg", "sandwich_plate.yaml"], check=True)
print(open("sandwich_plate.out").read())
subprocess.run(["opensg", "sandwich_plate.yaml", "D"], check=True)
