import numpy as np
import matplotlib.pyplot as plt
import time
import sys
sys.path.insert(0, "/home/tomi/optitrack/libmotioncapture")
import motioncapture
from utils.parameters import measurment_time
def is_in_roi(point, middle, z_min, z_max, R):
    if not (z_min < point[2] < z_max):
        return False
    else:
        r = np.sqrt((middle[0] - point[0])**2 + (middle[1] - point[1])**2)
        return r < R


def filter_points(points, middle, z_min, z_max, R):
    return [p[2] for p in points if is_in_roi(p, middle, z_min, z_max, R)]
def measure_z(points, middle, z_min, z_max, R,z_prev=None):
    candidates=filter_points(points, middle, z_min, z_max, R)
    if candidates == None and z_prev !=None:
        candidates=z_prev
    return np.mean(candidates)



def plot_and_save(z_values, duration):
    t = np.linspace(0, duration, len(z_values))

    plt.plot(t, z_values)
    plt.savefig("real.svg", format="svg")
    plt.show()

    np.savetxt("real.csv", z_values, delimiter=",")

def measure_data():
    optitrack_ip = "192.168.2.141"
    mc = motioncapture.connect("optitrack", {"hostname": optitrack_ip})
    mc.waitForNextFrame()
    bb2 = mc.rigidBodies.get("bb2")
    h = bb2.position
   
    start = time.time()
    print("Measuring data for {} seconds...".format(measurment_time))
    z_values=[]
    while time.time() - start < measurment_time:

        mc.waitForNextFrame()
        bb2 = mc.rigidBodies.get("bb2")
        h = bb2.position
        z = measure_z(
            mc.pointCloud,
            [h[0], h[1]],
            0,
            h[2] - 0.1,
            R=0.1
        )

        z_values.append(z)

   

    


    plot_and_save(z_values, measurment_time)
