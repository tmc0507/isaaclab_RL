"""Deployment helper: use the same reference point and units as V3 training."""
import math


def relative_goal(robot_x, robot_y, robot_yaw, goal_x, goal_y):
    """Map-frame meters and radians -> [body x, body y, range, sin, cos].

    Use a synchronized SLAM pose at the QCar body/root reference point.
    Call every policy tick. The map goal stays fixed until explicitly changed.
    """
    if not all(math.isfinite(v) for v in (robot_x,robot_y,robot_yaw,goal_x,goal_y)):
        raise ValueError("Invalid SLAM pose or goal; do not drive with stale/invalid localization.")
    dx,dy=goal_x-robot_x,goal_y-robot_y
    c,s=math.cos(robot_yaw),math.sin(robot_yaw)
    x,y=c*dx+s*dy,-s*dx+c*dy
    angle=math.atan2(y,x)
    return [x,y,math.hypot(x,y),math.sin(angle),math.cos(angle)]


if __name__ == "__main__":
    print(relative_goal(2.,1.,math.pi/2,5.,3.))
