import os
import sys
import math
import time
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'perception'))
from goal_projection import GoalProjection
from gt_perception_bridge import GroundTruthPerceptionBridge

class InstructionToGoalPipeline:
    """
    InstructionToGoalPipeline ties together:
    Text Instruction -> Language Grounding & GT Perception -> Goal Projection -> BasicNavigator Action Dispatch.
    Handles "Object Not Found / Not Visible" gracefully.
    """

    def __init__(self):
        self.projector = GoalProjection(fx=554.25, fy=554.25, cx=320.0, cy=240.0, standoff_distance=0.5)
        self.gt_bridge = GroundTruthPerceptionBridge()
        self.nav = BasicNavigator()

        print("Waiting for Nav2 lifecycle nodes to become active...", flush=True)
        self.nav.waitUntilNav2Active(localizer='amcl')
        print("✓ Nav2 stack active and ready for navigation goals!", flush=True)

    def execute_instruction(self, instruction_text, current_robot_pose):
        """
        Executes a natural-language instruction end-to-end.
        """
        print('=' * 60, flush=True)
        print(f"PROCESSING INSTRUCTION: '{instruction_text}'", flush=True)
        print(f"Current Robot Pose: {current_robot_pose}", flush=True)
        print('=' * 60, flush=True)

        # Step 1: Parse target query from instruction
        target_query = self._extract_target_query(instruction_text)
        print(f"Parsed Target Query: '{target_query}'", flush=True)

        # Step 2: Grounding & Perception Lookup
        gt_xyz, info = self.gt_bridge.query_object_ground_truth(target_query)

        if gt_xyz is None:
            err_msg = f"OBJECT NOT FOUND: Target object query '{target_query}' was not found in environment perception."
            print(f"❌ {err_msg}", flush=True)
            return {
                "status": "FAILED_OBJECT_NOT_FOUND",
                "message": err_msg,
                "target_query": target_query,
                "target_map": None,
                "goal_pose": None
            }

        print(f"✓ Grounded Target Object: '{info['name']}' at Ground-Truth Map Position {gt_xyz}", flush=True)

        # Step 3: Simulate 2D Bbox + Depth Sensor & Goal Projection
        bbox, depth_val = self.gt_bridge.get_simulated_2d_bbox_and_depth(target_query, current_robot_pose)

        if bbox is None:
            target_map = np.array(gt_xyz)
            goal_pose = self.projector.compute_standoff_goal_pose(target_map, current_robot_pose)
            print("  (Target outside camera FOV; computed 3D standoff pose directly from map pose)", flush=True)
        else:
            target_map, goal_pose = self.projector.process_detection_to_nav_goal(bbox, depth_val, current_robot_pose)

        print(f"✓ Computed Nav2 Standoff Goal Pose: [x={goal_pose[0]:.3f}, y={goal_pose[1]:.3f}, yaw={goal_pose[2]:.3f} rad ({math.degrees(goal_pose[2]):.1f} deg)]", flush=True)

        # Step 4: Dispatch Action Goal via BasicNavigator
        goal_msg = PoseStamped()
        goal_msg.header.frame_id = 'map'
        goal_msg.header.stamp = self.nav.get_clock().now().to_msg()
        goal_msg.pose.position.x = float(goal_pose[0])
        goal_msg.pose.position.y = float(goal_pose[1])
        goal_msg.pose.position.z = 0.0

        yaw = float(goal_pose[2])
        goal_msg.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.pose.orientation.w = math.cos(yaw / 2.0)

        print(f"Sending NavigateToPose goal to Nav2 -> ({goal_msg.pose.position.x:.2f}, {goal_msg.pose.position.y:.2f})...", flush=True)
        
        self.nav.goToPose(goal_msg)

        while not self.nav.isTaskComplete():
            time.sleep(0.2)

        result = self.nav.getResult()

        if result == TaskResult.SUCCEEDED:
            print(f"SUCCESS: Robot arrived at target '{info['name']}'! (Nav2 Result: SUCCEEDED)", flush=True)
            return {
                "status": "SUCCESS",
                "message": f"Successfully navigated to '{info['name']}'",
                "target_query": target_query,
                "target_map": target_map.tolist(),
                "goal_pose": goal_pose.tolist()
            }
        else:
            print(f"FAILURE: Nav2 path execution failed for '{info['name']}' (Result Code: {result}).", flush=True)
            return {
                "status": "NAV_FAILED",
                "message": f"Nav2 path planner/controller failed to reach '{info['name']}'",
                "target_query": target_query,
                "target_map": target_map.tolist(),
                "goal_pose": goal_pose.tolist()
            }

    def _extract_target_query(self, instruction):
        """Simple text parser extracting main target noun phrase."""
        clean = instruction.lower().replace("go to the ", "").replace("navigate to the ", "").replace("go to ", "").replace("find the ", "").strip()
        return clean
