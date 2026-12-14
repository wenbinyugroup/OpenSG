"""Unidirectional composite thermal expansion: the tutorial as a plain script. Run it in a folder holding thermal_expansion.yaml and thermal_expansion_loads.txt."""
import subprocess

subprocess.run(["opensg", "thermal_expansion.yaml"], check=True)
print(open("thermal_expansion.out").read())
subprocess.run(["opensg", "thermal_expansion.yaml", "D"], check=True)
