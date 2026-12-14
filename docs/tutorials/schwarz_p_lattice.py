"""Schwarz P lattice: the tutorial as a plain script. Run it in a folder holding schwarz_p_lattice.yaml."""
import subprocess

subprocess.run(["opensg", "schwarz_p_lattice.yaml"], check=True)
print(open("schwarz_p_lattice.out").read())
