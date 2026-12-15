"""Send one final instruction from stdin to the SJTU policy (never to cmd_vel)."""

import argparse
import json
import sys
import time

import rclpy
import yaml
from std_msgs.msg import String


def send_instruction(node, config_file, text: str, timeout_s: float = 45.0):
    """Wait for a usable N1 step with this text, not just a recorder matching the publisher."""
    text = text.strip()
    if not text:
        raise ValueError("No final English instruction; nothing sent.")
    with open(config_file, encoding="utf-8") as handle:
        topics = yaml.safe_load(handle)["topics"]
    topic = topics["instruction"]
    pub = node.create_publisher(String, topic, 1)  # reliable / volatile, like N1
    confirmed = False

    def on_info(msg):
        nonlocal confirmed
        if json.loads(msg.data).get("instruction") == text:
            confirmed = True

    # Volatile: a historical status from an earlier flight is not a receipt.
    node.create_subscription(String, topics["info"], on_info, 1)
    deadline = time.monotonic() + timeout_s
    retry_at = 0.0
    while rclpy.ok() and time.monotonic() < deadline:
        if time.monotonic() >= retry_at and pub.get_subscription_count():
            # Assignment of the same text is idempotent. Retry across DDS discovery;
            # never start a second episode or send a flight action from this process.
            pub.publish(String(data=text))
            retry_at = time.monotonic() + 3.0
        rclpy.spin_once(node, timeout_sec=0.1)
        if confirmed:
            node.get_logger().info(f"N1 decision confirmed for {topic}: {text!r}")
            return
    raise TimeoutError(f"No N1 decision confirmed the final instruction on {topic}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    args = parser.parse_args(argv)
    text = sys.stdin.read()
    rclpy.init(args=[])
    node = rclpy.create_node("n1_instruction_sender")
    try:
        send_instruction(node, args.config_file, text)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

