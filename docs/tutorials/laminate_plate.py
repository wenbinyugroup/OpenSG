"""Laminate plate: the tutorial as a plain script. Run it in a folder holding laminate_plate.yaml."""
import subprocess

subprocess.run(["opensg", "laminate_plate.yaml"], check=True)
print(open("laminate_plate.out").read())
