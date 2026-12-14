"""Square tube: the tutorial as a plain script. Run it in a folder holding square_tube.yaml."""
import subprocess

subprocess.run(["opensg", "square_tube.yaml"], check=True)
print(open("square_tube.out").read())
