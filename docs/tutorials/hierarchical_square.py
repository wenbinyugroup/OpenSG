"""Hierarchical square: the tutorial as a plain script. Run it in a folder holding hierarchical_square.yaml."""
import subprocess

subprocess.run(["opensg", "hierarchical_square.yaml"], check=True)
print(open("hierarchical_square.out").read())
