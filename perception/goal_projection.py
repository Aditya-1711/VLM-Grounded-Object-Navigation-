import numpy as np
import math

class GoalProjection:
    """
    GoalProjection converts 2D bounding boxes [x1, y1, x2, y2] + depth maps/values
    into 3D camera-frame coordinates (Xc, Yc, Zc), transforms them into the 3D global
    map frame (Xmap, Ymap, Zmap), and computes a Nav2 standoff goal pose (xg, yg, yaw_g).
    """

    def __init__(self, fx=554.25, fy=554.25, cx=320.0, cy=240.0, standoff_distance=0.5):
        """
        :param fx, fy: Focal lengths in pixels (Intel RealSense R200 default sim intrinsics)
        :param cx, cy: Principal point pixel coordinates (image center)
        :param standoff_distance: Distance in meters to stop before target object
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.standoff_distance = standoff_distance

    def bbox_center(self, bbox):
        """Returns center pixel (u, v) for [x1, y1, x2, y2]."""
        u_center = (bbox[0] + bbox[2]) / 2.0
        v_center = (bbox[1] + bbox[3]) / 2.0
        return u_center, v_center

    def project_2d_to_3d_camera(self, u, v, depth):
        """
        Pinhole camera back-projection from 2D pixel (u, v) and depth Z -> 3D Camera Frame (Xc, Yc, Zc).
        """
        if depth <= 0:
            raise ValueError(f"Invalid depth value: {depth} meters")

        Xc = ((u - self.cx) * depth) / self.fx
        Yc = ((v - self.cy) * depth) / self.fy
        Zc = depth
        return np.array([Xc, Yc, Zc])

    def transform_camera_to_map(self, point_camera, robot_pose_map, T_robot_camera=None):
        """
        Transforms 3D point in camera frame to 3D point in global map frame.
        
        :param point_camera: [Xc, Yc, Zc] in optical camera frame (X-right, Y-down, Z-forward)
        :param robot_pose_map: [x_r, y_r, yaw_r] robot pose in map frame
        :param T_robot_camera: Optional 4x4 extrinsics matrix from camera frame to base_footprint.
                               Default assumes camera mounted +0.1m forward, +0.2m high on robot.
        """
        xr, yr, yaw_r = robot_pose_map

        # Standard ROS camera optical frame to robot base_footprint (X-forward, Y-left, Z-up):
        # Camera Xc (right) -> Robot -Y
        # Camera Yc (down)  -> Robot -Z
        # Camera Zc (forward) -> Robot +X
        Xc, Yc, Zc = point_camera

        # Camera position relative to robot base_footprint (extrinsics)
        cam_offset_x = 0.10  # 10 cm forward
        cam_offset_y = 0.00
        cam_offset_z = 0.20  # 20 cm high

        # Point in robot base_footprint frame:
        X_robot = cam_offset_x + Zc
        Y_robot = cam_offset_y - Xc
        Z_robot = cam_offset_z - Yc

        # Transform from robot frame (base_footprint) to global map frame:
        cos_yaw = math.cos(yaw_r)
        sin_yaw = math.sin(yaw_r)

        X_map = xr + (X_robot * cos_yaw - Y_robot * sin_yaw)
        Y_map = yr + (X_robot * sin_yaw + Y_robot * cos_yaw)
        Z_map = Z_robot

        return np.array([X_map, Y_map, Z_map])

    def compute_standoff_goal_pose(self, target_map, robot_pose_map):
        """
        Computes a Nav2 goal pose (x_goal, y_goal, yaw_goal) that stops at
        `standoff_distance` meters before target_map facing towards it.
        """
        xr, yr, _ = robot_pose_map
        xt, yt, _ = target_map

        dx = xt - xr
        dy = yt - yr
        dist = math.sqrt(dx * dx + dy * dy)

        if dist < self.standoff_distance:
            # Robot is already closer than standoff distance
            x_goal = xr
            y_goal = yr
            yaw_goal = math.atan2(dy, dx)
        else:
            # Stand off by standoff_distance along vector from robot to target
            unit_dx = dx / dist
            unit_dy = dy / dist

            x_goal = xt - (unit_dx * self.standoff_distance)
            y_goal = yt - (unit_dy * self.standoff_distance)
            yaw_goal = math.atan2(dy, dx)

        return np.array([x_goal, y_goal, yaw_goal])

    def process_detection_to_nav_goal(self, bbox, depth_val, robot_pose_map):
        """
        Full end-to-end pipeline: 2D bbox + depth -> 3D camera -> 3D map -> Nav2 standoff goal pose.
        
        :param bbox: [x1, y1, x2, y2]
        :param depth_val: Depth in meters
        :param robot_pose_map: [x_r, y_r, yaw_r]
        :return: (target_map_3d, goal_pose_3d)
        """
        u, v = self.bbox_center(bbox)
        point_cam = self.project_2d_to_3d_camera(u, v, depth_val)
        target_map = self.transform_camera_to_map(point_cam, robot_pose_map)
        goal_pose = self.compute_standoff_goal_pose(target_map, robot_pose_map)
        return target_map, goal_pose
