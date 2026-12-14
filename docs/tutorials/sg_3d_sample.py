"""3-D SG sample: the tutorial as a plain script. Run it in a folder holding sg_3d_sample.yaml and sg_3d_sample_loads.txt."""
import subprocess

subprocess.run(["opensg", "sg_3d_sample.yaml"], check=True)
print(open("sg_3d_sample.out").read())
subprocess.run(["opensg", "sg_3d_sample.yaml", "D"], check=True)
