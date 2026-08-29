import subprocess
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped

def launch_simulation():
    """Launches Nav2 Minimal TB3 Gazebo Sim bringup in ROS 2 Jazzy."""
    cmd = [
        "ros2", "launch", "nav2_bringup", "tb3_simulation_launch.py", "headless:=False"
    ]
    print(f"Launching simulation: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd)

def publish_initial_pose(x=-2.0, y=-0.5, yaw=0.0):
    """Publishes initial pose to AMCL localization node."""
    rclpy.init()
    node = Node('sim_bringup_initial_pose')
    pub = node.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
    time.sleep(1.0)

    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = 'map'
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.pose.pose.position.x = x
    msg.pose.pose.position.y = y
    msg.pose.pose.position.z = 0.0
    msg.pose.pose.orientation.w = 1.0

    for _ in range(5):
        pub.publish(msg)
        time.sleep(0.2)

    node.destroy_node()
    rclpy.shutdown()
    print(f"✓ Initial pose set at x={x}, y={y}", flush=True)

if __name__ == '__main__':
    publish_initial_pose()
