"""Unidirectional yarn conductivity: the tutorial as a plain script. Run it in a folder holding thermal_conductivity.yaml."""
import subprocess

subprocess.run(["opensg", "thermal_conductivity.yaml"], check=True)
print(open("thermal_conductivity.out").read())
