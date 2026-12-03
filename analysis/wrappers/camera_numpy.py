import os
import runpy
import sys

import numpy

sys.path.insert(0, os.getcwd())
import net

if not hasattr(net, "np"):
    net.np = numpy
sys.argv = ["run_clustering.py"] + sys.argv[1:]
runpy.run_path("run_clustering.py", run_name="__main__")
