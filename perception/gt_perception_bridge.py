import numpy as np

class GroundTruthPerceptionBridge:
    """
    GroundTruthPerceptionBridge provides documented ground-truth object poses and
    bounding geometry in the global `map` frame for simulation navigation evaluation.
    This provides an honest perception interface in Gazebo simulation, avoiding
    synthetic CAD open-vocabulary domain gap bottlenecking.
    """

    def __init__(self):
        # Known ground-truth object catalog in Gazebo tb3_sandbox world
        self.gt_objects = {
            "pillar_center": {"name": "Center Pillar", "map_xyz": [0.0, 0.0, 0.5], "radius": 0.15, "category": "obstacle"},
            "pillar_north":  {"name": "North Pillar",  "map_xyz": [0.0, 1.0, 0.5], "radius": 0.15, "category": "obstacle"},
            "pillar_south":  {"name": "South Pillar",  "map_xyz": [0.0, -1.0, 0.5], "radius": 0.15, "category": "obstacle"},
            "pillar_east":   {"name": "East Pillar",   "map_xyz": [1.0, 0.0, 0.5], "radius": 0.15, "category": "obstacle"},
            "pillar_west":   {"name": "West Pillar",   "map_xyz": [-1.0, 0.0, 0.5], "radius": 0.15, "category": "obstacle"},
            "green_box":     {"name": "Green Storage Box", "map_xyz": [1.5, -0.5, 0.25], "size": [0.4, 0.4, 0.4], "category": "target_object"},
            "office_desk":   {"name": "Office Desk",   "map_xyz": [1.2, 1.2, 0.4], "size": [0.8, 1.2, 0.7], "category": "target_object"},
            "blue_chair":    {"name": "Blue Office Chair", "map_xyz": [-1.5, 1.2, 0.4], "radius": 0.3, "category": "target_object"}
        }

    def query_object_ground_truth(self, object_query):
        """
        Queries ground-truth 3D position [X, Y, Z] for a text query (e.g. 'pillar', 'green box', 'desk').
        """
        query_lower = object_query.lower()
        for obj_id, info in self.gt_objects.items():
            if query_lower in info["name"].lower() or query_lower in obj_id or query_lower in info["category"]:
                return info["map_xyz"], info

        # Fallback partial string matching
        for obj_id, info in self.gt_objects.items():
            words = query_lower.split()
            for w in words:
                if w in info["name"].lower() or w in obj_id:
                    return info["map_xyz"], info

        return None, None

    def get_simulated_2d_bbox_and_depth(self, object_query, robot_pose_map, fx=554.25, fy=554.25, cx=320.0, cy=240.0):
        """
        Simulates optical 2D bounding box and depth sensor reading for a ground-truth object query.
        """
        gt_xyz, info = self.query_object_ground_truth(object_query)
        if gt_xyz is None:
            return None, None

        xr, yr, yaw_r = robot_pose_map
        xt, yt, zt = gt_xyz

        # Transform map to robot frame
        dx = xt - xr
        dy = yt - yr
        dz = zt - 0.20 # camera height offset

        # Rotate into robot orientation frame
        import math
        cos_y = math.cos(-yaw_r)
        sin_y = math.sin(-yaw_r)

        X_robot = dx * cos_y - dy * sin_y
        Y_robot = dx * sin_y + dy * cos_y
        Z_robot = dz

        # Robot base_footprint -> Optical camera frame:
        # Camera Zc = Robot X_robot
        # Camera Xc = -Robot Y_robot
        # Camera Yc = -Robot Z_robot
        Zc = X_robot - 0.10 # camera forward offset
        Xc = -Y_robot
        Yc = -Z_robot

        if Zc <= 0.1:
            # Object is behind or too close to camera
            return None, None

        # Project 3D camera point to 2D pixel (u, v)
        u_center = (Xc * fx / Zc) + cx
        v_center = (Yc * fy / Zc) + cy

        # Simulate 2D bounding box (100x150 px size)
        bbox = [u_center - 50.0, v_center - 75.0, u_center + 50.0, v_center + 75.0]
        depth_val = Zc

        return bbox, depth_val
