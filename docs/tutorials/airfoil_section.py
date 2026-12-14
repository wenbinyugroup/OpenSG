"""Airfoil section: the tutorial as a plain script. Run it in a folder holding airfoil_section.yaml."""
import subprocess

subprocess.run(["opensg", "airfoil_section.yaml"], check=True)
print(open("airfoil_section.out").read())
