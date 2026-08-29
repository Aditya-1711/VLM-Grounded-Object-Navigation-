import os
import sys
import time
import rclpy
from instruction_to_goal_node import InstructionToGoalPipeline

def log(msg=""):
    print(msg, flush=True)

def main():
    log("=" * 70)
    log(" PHASE 3: END-TO-END PIPELINE INTEGRATION TEST (LIVE SIMULATION)")
    log("=" * 70)

    rclpy.init()
    pipeline = InstructionToGoalPipeline()

    # Initial robot pose after Phase 0 AMCL pose initialization
    current_robot_pose = [-2.0, -0.5, 0.0]

    test_instructions = [
        {
            "id": 1,
            "text": "navigate to the west pillar",
            "expected_status": "SUCCESS",
            "expected_target": [-1.0, 0.0]
        },
        {
            "id": 2,
            "text": "navigate to the center pillar",
            "expected_status": "SUCCESS",
            "expected_target": [0.0, 0.0]
        },
        {
            "id": 3,
            "text": "go to the red airplane", # Object Not Found Negative Control Fallback
            "expected_status": "FAILED_OBJECT_NOT_FOUND",
            "expected_target": None
        }
    ]

    results_summary = []

    for tc in test_instructions:
        log("\n" + "-" * 60)
        log(f"TEST INSTRUCTION {tc['id']}: '{tc['text']}'")
        log("-" * 60)

        t_start = time.time()
        res = pipeline.execute_instruction(tc['text'], current_robot_pose)
        t_elapsed = time.time() - t_start

        log(f"\nExecution Result for Instruction {tc['id']}:")
        log(f"  Status: {res['status']}")
        log(f"  Message: {res['message']}")
        log(f"  Execution Time: {t_elapsed:.2f} seconds")

        if res['status'] == tc['expected_status']:
            log(f"  -> PASSED: Expected status '{tc['expected_status']}' matched!")
            results_summary.append((tc['text'], res['status'], "PASSED"))
            if res['goal_pose'] is not None:
                current_robot_pose = res['goal_pose']
        else:
            log(f"  -> FAILED: Expected '{tc['expected_status']}' but got '{res['status']}'")
            results_summary.append((tc['text'], res['status'], "FAILED"))

    log("\n" + "=" * 70)
    log(" PHASE 3 INTEGRATION SUMMARY:")
    for text, status, result in results_summary:
        log(f"  [{result}] Instruction: '{text}' -> Status: {status}")
    log("=" * 70)

    rclpy.shutdown()

if __name__ == '__main__':
    main()
