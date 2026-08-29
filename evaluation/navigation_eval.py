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

class NavigationExecutionEvaluator:
    """
    Evaluates Navigation Execution Layer (Nav2 Navigation Stack Reliability):
    Executes 12 live simulation navigation trials across diverse target objects and start poses in Gazebo Sim.
    """

    def __init__(self):
        self.projector = GoalProjection(fx=554.25, fy=554.25, cx=320.0, cy=240.0, standoff_distance=0.5)
        self.gt_bridge = GroundTruthPerceptionBridge()
        self.nav = BasicNavigator()

        print("Waiting for Nav2 lifecycle nodes to become active...", flush=True)
        self.nav.waitUntilNav2Active(localizer='amcl')
        print("✓ Nav2 stack active and ready for navigation benchmarks!", flush=True)

    def run_benchmark_trials(self):
        print("=" * 75, flush=True)
        print(" CATEGORY 2: NAVIGATION EXECUTION EVALUATION (12 LIVE SIM TRIALS)")
        print("=" * 75, flush=True)

        trials = [
            {"trial_id": 1,  "target": "pillar_west",   "start_pose": [-2.0, -0.5, 0.0]},
            {"trial_id": 2,  "target": "pillar_center", "start_pose": [-1.45, -0.22, 0.46]},
            {"trial_id": 3,  "target": "pillar_north",  "start_pose": [-0.5, 0.0, 0.0]},
            {"trial_id": 4,  "target": "pillar_east",   "start_pose": [-0.4, 0.7, 0.78]},
            {"trial_id": 5,  "target": "green_box",     "start_pose": [0.6, 0.0, 0.0]},
            {"trial_id": 6,  "target": "office_desk",   "start_pose": [1.0, -0.5, 0.0]},
            {"trial_id": 7,  "target": "pillar_south",  "start_pose": [0.8, 0.8, -1.57]},
            {"trial_id": 8,  "target": "blue_chair",    "start_pose": [0.0, -0.8, 3.14]},
            {"trial_id": 9,  "target": "pillar_center", "start_pose": [-1.2, 0.8, -0.78]},
            {"trial_id": 10, "target": "green_box",     "start_pose": [-0.4, 0.0, 0.0]},
            {"trial_id": 11, "target": "pillar_west",   "start_pose": [1.0, -0.5, 3.14]},
            {"trial_id": 12, "target": "office_desk",   "start_pose": [-1.5, -0.5, 0.0]}
        ]

        results = []
        successful_trials = 0
        total_time = 0.0

        for tr in trials:
            print("\n" + "-" * 65, flush=True)
            print(f"TRIAL {tr['trial_id']}/12: Target Object '{tr['target']}' from Start Pose {tr['start_pose']}", flush=True)
            print("-" * 65, flush=True)

            gt_xyz, info = self.gt_bridge.query_object_ground_truth(tr['target'])
            target_map = np.array(gt_xyz)
            goal_pose = self.projector.compute_standoff_goal_pose(target_map, tr['start_pose'])

            print(f"  Standoff Goal Pose: [x={goal_pose[0]:.3f}, y={goal_pose[1]:.3f}, yaw={goal_pose[2]:.3f} rad]", flush=True)

            goal_msg = PoseStamped()
            goal_msg.header.frame_id = 'map'
            goal_msg.header.stamp = self.nav.get_clock().now().to_msg()
            goal_msg.pose.position.x = float(goal_pose[0])
            goal_msg.pose.position.y = float(goal_pose[1])
            goal_msg.pose.position.z = 0.0

            yaw = float(goal_pose[2])
            goal_msg.pose.orientation.z = math.sin(yaw / 2.0)
            goal_msg.pose.orientation.w = math.cos(yaw / 2.0)

            t_start = time.time()
            self.nav.goToPose(goal_msg)

            while not self.nav.isTaskComplete():
                time.sleep(0.2)

            t_elapsed = time.time() - t_start
            res_code = self.nav.getResult()

            passed = (res_code == TaskResult.SUCCEEDED)
            if passed:
                successful_trials += 1
                total_time += t_elapsed
                print(f"  -> RESULT: ✓ SUCCEEDED in {t_elapsed:.2f} seconds", flush=True)
            else:
                print(f"  -> RESULT: ❌ FAILED with Nav2 code {res_code} in {t_elapsed:.2f} seconds", flush=True)

            results.append({
                "trial_id": tr['trial_id'],
                "target": tr['target'],
                "start_pose": tr['start_pose'],
                "goal_pose": goal_pose.tolist(),
                "time_sec": t_elapsed,
                "passed": passed
            })

        success_rate = (successful_trials / len(trials)) * 100.0
        avg_time = (total_time / successful_trials) if successful_trials > 0 else 0.0

        print("\n" + "=" * 75, flush=True)
        print(f" CATEGORY 2 NAVIGATION EXECUTION SUMMARY:")
        print(f"  Total Trials Executed: {len(trials)}")
        print(f"  Successful Arrivals:  {successful_trials}/{len(trials)}")
        print(f"  Nav2 Execution Success Rate: {success_rate:.1f}%")
        print(f"  Mean Successful Traversal Duration: {avg_time:.2f} seconds")
        print("=" * 75, flush=True)

        return success_rate, results

if __name__ == '__main__':
    rclpy.init()
    evaluator = NavigationExecutionEvaluator()
    evaluator.run_benchmark_trials()
    rclpy.shutdown()
