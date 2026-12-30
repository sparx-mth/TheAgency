"""Read-only demo captions and Gazebo Classic GUI markers (invisible to sensors)."""

import argparse
import json
import math
import subprocess

import yaml


def decision_caption(info):
    if info.get('from_curve'):
        backend = 'TRT' if info.get('s1_backend') == 'tensorrt' else 'backend unconfirmed'
        return (f"S2 pixel {info.get('pixel_goal')} -> S1 ({backend}): "
                f"{info['traj_pts']} points, {info['traj_m']:.2f} m")
    return f"{info.get('action') or 'idle'}; no new S1 curve this step"


def route_markers(xyz):
    """Use stable IDs so a replan replaces the old path; clear both on STOP or turn."""
    namespace = 'ns:"n1_committed" visibility:GUI'
    if len(xyz) < 2 or not all(math.isfinite(c) for p in xyz for c in p):
        return [f'{namespace} action:DELETE_ALL']
    points = ['x:%.5f y:%.5f z:%.5f' % p for p in xyz]
    line = f'{namespace} id:1 type:LINE_STRIP material {{script {{name:"Gazebo/Yellow"}}}} '
    endpoint = (f'{namespace} id:2 type:SPHERE scale {{x:0.14 y:0.14 z:0.14}} '
                f'pose {{position {{{points[-1]}}} orientation {{w:1}}}} '
                'material {script {name:"Gazebo/Green"}}')
    return [line + ' '.join('point {' + p + '}' for p in points), endpoint]


def main(argv=None):
    import rclpy
    from nav_msgs.msg import Path
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--container', required=True)
    args = parser.parse_args(argv)
    with open(args.config_file, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    rclpy.init(args=[])
    node = rclpy.create_node('n1_demo_observer')
    last = None

    def info(msg):
        nonlocal last
        data = json.loads(msg.data)
        if data.get('decision_time') != last:
            last = data['decision_time']
            print('[SLOW HEAD -> FAST HEAD]: ' + decision_caption(data), flush=True)

    def route(msg):
        if msg.header.frame_id != cfg['frames']['world']:
            node.get_logger().error('Ignoring non-world-frame demo marker')
            return
        points = [(p.pose.position.x, p.pose.position.y, p.pose.position.z) for p in msg.poses]
        try:
            for marker in route_markers(points):
                subprocess.run(['docker', 'exec', args.container, 'gz', 'marker', '-m', marker],
                               check=True, timeout=4, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            node.get_logger().warning(f'Gazebo marker unavailable: {exc}; see the live trajectory panel')

    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(String, cfg['topics']['info'], info, qos)
    node.create_subscription(Path, cfg['topics']['trajectory'], route, qos)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

