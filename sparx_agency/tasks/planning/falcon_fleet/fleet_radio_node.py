"""The only path between drones: /fleet/out/<id> -> Radio -> /fleet/in/<peer>.

  python -m sparx_agency.tasks.planning.falcon_fleet.fleet_radio_node \
      --ros-args -p config:=<yaml> -p run_dir:=<dir> -p use_sim_time:=true
"""
from __future__ import annotations

import os
from functools import partial

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from sparx_agency.core.planning.exploration.fleet.codec import kind_of
from sparx_agency.core.planning.exploration.fleet.radio import Radio
from sparx_agency.tasks.planning.falcon_fleet import config as fleet_config
from sparx_agency.tasks.planning.falcon_fleet.metrics import MetricsLog

DELIVER_HZ = 50.0
METRICS_PERIOD_S = 5.0


class FleetRadioNode(Node):

    def __init__(self):
        super().__init__("fleet_radio")
        config_path = self.declare_parameter("config", "").value
        run_dir = self.declare_parameter("run_dir", "").value
        if not config_path or not run_dir:
            raise ValueError("config and run_dir parameters are required")
        cfg = fleet_config.load(config_path)
        self.traffic = MetricsLog(os.path.join(run_dir, "radio_traffic.jsonl"))
        self.radio = Radio(list(cfg.drones), cfg.radio, record=self.traffic.write)
        self.metrics = MetricsLog(os.path.join(run_dir, "radio.jsonl"))
        self.inboxes = {d: self.create_publisher(String, "/fleet/in/" + d, 100) for d in cfg.drones}
        for drone in cfg.drones:
            self.create_subscription(String, "/fleet/out/" + drone, partial(self._on_out, drone), 100)
        self.create_timer(1.0 / DELIVER_HZ, self._deliver)
        self.create_timer(METRICS_PERIOD_S, self._record)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_out(self, sender: str, msg: String) -> None:
        self.radio.send(sender, msg.data, kind_of(msg.data), self._now())

    def _deliver(self) -> None:
        for receiver, payload in self.radio.deliver(self._now()):
            self.inboxes[receiver].publish(String(data=payload))

    def _record(self) -> None:
        stats = self.radio.stats
        self.metrics.write(t=round(self._now(), 2),
                           sent_bytes={d: s.sent_bytes for d, s in stats.items()},
                           sent_messages={d: s.sent_messages for d, s in stats.items()},
                           throttled={d: s.throttled_messages for d, s in stats.items()},
                           withheld={d: s.withheld_messages for d, s in stats.items()},
                           lost={d: s.lost_deliveries for d, s in stats.items()},
                           bytes_by_type={d: dict(s.by_type) for d, s in stats.items()})


def main() -> None:
    rclpy.init()
    node = FleetRadioNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._record()
        node.metrics.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
