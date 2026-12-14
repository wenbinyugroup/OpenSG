"""Solvers: the tutorial as a plain script. Run it in a folder holding solvers.yaml."""
import subprocess

subprocess.run(["opensg", "solvers.yaml"], check=True)
print(open("solvers.out").read())
