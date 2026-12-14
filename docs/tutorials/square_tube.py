"""Square tube: the tutorial as a plain script. Run it in a folder holding square_tube.yaml and square_tube_loads.txt."""
import subprocess

subprocess.run(["opensg", "square_tube.yaml"], check=True)
print(open("square_tube.out").read())
subprocess.run(["opensg", "square_tube.yaml", "D"], check=True)
