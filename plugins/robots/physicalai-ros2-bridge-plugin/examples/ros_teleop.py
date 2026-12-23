"""Relay joint positions from a leader arm to a follower arm over rosbridge.

Both arms are ``physicalai_ros2_bridge_plugin.robot.RosRobot`` instances: the
leader is read-only, the follower receives the leader's joint positions.

Joint names default to the SO-ARM101 order.

Usage examples::

    # Two arms on one rosbridge server, different topic namespaces
    uv run python ros_teleop.py \\
        --leader-joint-states-topic /leader/joint_states \\
        --follower-joint-states-topic /follower/joint_states \\
        --follower-command-topic /follower/joint_trajectory_controller/joint_trajectory

    # Arms on separate rosbridge servers
    uv run python ros_teleop.py \\
        --leader-host 192.168.1.10 \\
        --follower-host 192.168.1.11

Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time

from physicalai.robot import connect
from physicalai_ros2_bridge_plugin.constants import (
    DEFAULT_ROSBRIDGE_HOST,
    DEFAULT_ROSBRIDGE_PORT,
    FLOAT64_MULTI_ARRAY_MESSAGE_TYPE,
    JOINT_TRAJECTORY_MESSAGE_TYPE,
)
from physicalai_ros2_bridge_plugin.robot import RosRobot

SO_ARM101_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_flex_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
    "gripper_joint",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Relay leader arm joint positions to a follower arm via rosbridge."
    )
    parser.add_argument(
        "--joints",
        nargs="+",
        default=SO_ARM101_JOINTS,
        help="Joint names, in the order used for observations and actions (default: SO-ARM101).",
    )
    parser.add_argument(
        "--leader-host",
        default=DEFAULT_ROSBRIDGE_HOST,
        help=f"Leader rosbridge host (default {DEFAULT_ROSBRIDGE_HOST}).",
    )
    parser.add_argument(
        "--leader-port",
        type=int,
        default=DEFAULT_ROSBRIDGE_PORT,
        help=f"Leader rosbridge websocket port (default {DEFAULT_ROSBRIDGE_PORT}).",
    )
    parser.add_argument(
        "--leader-joint-states-topic",
        default="/leader/joint_states",
        help="Leader sensor_msgs/JointState topic.",
    )
    parser.add_argument(
        "--follower-host",
        default=DEFAULT_ROSBRIDGE_HOST,
        help=f"Follower rosbridge host (default {DEFAULT_ROSBRIDGE_HOST}).",
    )
    parser.add_argument(
        "--follower-port",
        type=int,
        default=DEFAULT_ROSBRIDGE_PORT,
        help=f"Follower rosbridge websocket port (default {DEFAULT_ROSBRIDGE_PORT}).",
    )
    parser.add_argument(
        "--follower-joint-states-topic",
        default="/follower/joint_states",
        help="Follower sensor_msgs/JointState topic.",
    )
    parser.add_argument(
        "--follower-command-topic",
        default="/follower/joint_trajectory_controller/joint_trajectory",
        help="Follower command topic.",
    )
    parser.add_argument(
        "--follower-command-message-type",
        choices=[JOINT_TRAJECTORY_MESSAGE_TYPE, FLOAT64_MULTI_ARRAY_MESSAGE_TYPE],
        default=JOINT_TRAJECTORY_MESSAGE_TYPE,
        help="Message type published on the follower command topic.",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=30.0,
        help="Teleoperation loop rate in Hz (default 30).",
    )

    args = parser.parse_args()

    if args.rate <= 0:
        parser.error("--rate must be positive")

    leader = RosRobot(
        joint_order=args.joints,
        host=args.leader_host,
        port=args.leader_port,
        joint_states_topic=args.leader_joint_states_topic,
        role="leader",
    )
    follower = RosRobot(
        joint_order=args.joints,
        host=args.follower_host,
        port=args.follower_port,
        joint_states_topic=args.follower_joint_states_topic,
        command_topic=args.follower_command_topic,
        command_message_type=args.follower_command_message_type,
        role="follower",
    )

    running = True

    def _signal_handler(signum: int, frame: object | None) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    period = 1.0 / args.rate

    with connect(leader) as l, connect(follower) as f:
        print(f"Leader joint order:   {leader.joint_names}", file=sys.stderr)
        print(f"Follower joint order: {follower.joint_names}", file=sys.stderr)
        print(f"Teleoperating at {args.rate} Hz. Press Ctrl+C to stop.", file=sys.stderr)

        while running:
            loop_start = time.monotonic()

            obs = leader.get_observation()

            follower.send_action(obs.joint_positions.copy(), goal_time=period)

            pos_str = "  ".join(f"{v:7.3f}" for v in obs.joint_positions)
            print(f"[{obs.timestamp:13.3f}]  {pos_str}")

            sleep_time = period - (time.monotonic() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    main()