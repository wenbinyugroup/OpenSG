"""Laminate plate: the tutorial as a plain script. Run it in a folder holding laminate_plate.yaml and laminate_plate_loads.txt."""
import subprocess

subprocess.run(["opensg", "laminate_plate.yaml"], check=True)
print(open("laminate_plate.out").read())
subprocess.run(["opensg", "laminate_plate.yaml", "D"], check=True)
