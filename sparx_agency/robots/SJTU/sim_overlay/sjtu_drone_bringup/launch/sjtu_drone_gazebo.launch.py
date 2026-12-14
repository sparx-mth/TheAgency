#!/usr/bin/env python3
# Copyright 2023 Georg Novotny
#
# Licensed under the GNU GENERAL PUBLIC LICENSE, Version 3.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.gnu.org/licenses/gpl-3.0.en.html
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import tempfile
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource

import xacro

from sjtu_drone_bringup.fleet_spawn import (
    namespaced_params, parse_fleet, spawn_argument, with_camera_rates, with_side_camera, without_body_name)


def drone_nodes(xacro_file, params_path, namespace, spawn, use_sim_time, in_fleet=False):
    """One aircraft: its own URDF (namespace baked in), state publishers, spawn and world->odom TF."""
    robot_desc = xacro.process_file(xacro_file, mappings={"params_path": params_path}).toxml()
    if in_fleet:
        robot_desc = with_camera_rates(without_body_name(robot_desc))
        if os.environ.get("SJTU_SIDE_CAM") == "1":
            robot_desc = with_side_camera(robot_desc, namespace)
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             name="robot_state_publisher", namespace=namespace, output="screen",
             parameters=[{"use_sim_time": use_sim_time, "robot_description": robot_desc,
                          "frame_prefix": namespace + "/"}],
             arguments=[robot_desc]),
        Node(package="joint_state_publisher", executable="joint_state_publisher",
             name="joint_state_publisher", namespace=namespace, output="screen"),
        Node(package="sjtu_drone_bringup", executable="spawn_drone",
             arguments=[robot_desc, namespace, spawn], output="screen"),
        Node(package="tf2_ros", executable="static_transform_publisher",
             arguments=["0", "0", "0", "0", "0", "0", "world", f"{namespace}/odom"], output="screen"),
    ]


def fleet_nodes(xacro_file, yaml_file_path, fleet_text, use_sim_time):
    """SJTU_DRONES set: one drone_nodes() per entry, each with a namespaced copy of drone.yaml."""
    with open(yaml_file_path, "r") as f:
        params_text = f.read()
    nodes = []
    for drone in parse_fleet(fleet_text):
        params = tempfile.NamedTemporaryFile("w", suffix="_%s.yaml" % drone.namespace.strip("/"), delete=False)
        with params:
            params.write(namespaced_params(params_text, drone.namespace))
        print("fleet drone %s at %s" % (drone.namespace, spawn_argument(drone)))
        nodes += drone_nodes(xacro_file, params.name, drone.namespace, spawn_argument(drone), use_sim_time,
                             in_fleet=True)
    return nodes


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time", default="true")
    use_gui = DeclareLaunchArgument("use_gui", default_value="true", choices=["true", "false"],
                                    description="Whether to execute gzclient")
    xacro_file_name = "sjtu_drone.urdf.xacro"
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')
    xacro_file = os.path.join(
        get_package_share_directory("sjtu_drone_description"),
        "urdf", xacro_file_name
    )
    yaml_file_path = os.path.join(
        get_package_share_directory('sjtu_drone_bringup'),
        'config', 'drone.yaml'
    )

    fleet_text = os.environ.get("SJTU_DRONES", "")
    if fleet_text:
        aircraft = fleet_nodes(xacro_file, yaml_file_path, fleet_text, use_sim_time)
    else:
        with open(yaml_file_path, 'r') as f:
            model_ns = yaml.load(f, Loader=yaml.FullLoader)["namespace"]
        print("namespace: ", model_ns)
        # Spawn pose "x,y,z" or "x,y,z,yaw" from SJTU_DRONE_SPAWN; empty spawns
        # where it always did, so a search campaign can vary it per trial.
        aircraft = drone_nodes(xacro_file, yaml_file_path, model_ns,
                               os.environ.get("SJTU_DRONE_SPAWN", ""), use_sim_time)


    world_file_default = "/root/drone_workspace/gazebo_models_worlds_collection/worlds/office_cpr.world"

    world_file = LaunchConfiguration('world', default=world_file_default)

    world = DeclareLaunchArgument(
        name='world',
        default_value=world_file_default,
        description='Full path to world file to load'
    )

    def launch_gzclient(context, *args, **kwargs):
        if context.launch_configurations.get('use_gui') == 'true':
            return [IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(pkg_gazebo_ros, 'launch', 'gzclient.launch.py')
                ),
                launch_arguments={'verbose': 'true'}.items()
            )]
        return []

    return LaunchDescription([
        world,
        use_gui,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg_gazebo_ros, 'launch', 'gzserver.launch.py')
            ),
            launch_arguments={'world': world_file,
                              'verbose': "true",
                              'extra_gazebo_args': 'verbose'}.items()
        ),

        OpaqueFunction(function=launch_gzclient),
        *aircraft,
    ])
