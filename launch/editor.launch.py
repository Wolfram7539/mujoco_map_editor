import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('mujoco_map_editor')
    return LaunchDescription([
        DeclareLaunchArgument('map_path', default_value=''),
        DeclareLaunchArgument('semantic_map_path', default_value=''),
        DeclareLaunchArgument('output_directory', default_value=''),
        DeclareLaunchArgument('frame_id', default_value='map'),
        DeclareLaunchArgument('voxel_size', default_value='0.20'),
        DeclareLaunchArgument('voxel_yaw_deg', default_value='0.0'),
        DeclareLaunchArgument('landing_aware_floors', default_value='false'),
        Node(package='mujoco_map_editor', executable='editor', output='screen',
             on_exit=[EmitEvent(event=Shutdown(reason='Map editor closed'))],
             parameters=[{'map_path': ParameterValue(LaunchConfiguration('map_path'), value_type=str),
                          'semantic_map_path': ParameterValue(LaunchConfiguration('semantic_map_path'), value_type=str),
                          'output_directory': ParameterValue(LaunchConfiguration('output_directory'), value_type=str),
                          'frame_id': LaunchConfiguration('frame_id'),
                          'voxel_size': ParameterValue(LaunchConfiguration('voxel_size'),
                                                       value_type=float),
                          'voxel_yaw_deg': ParameterValue(
                              LaunchConfiguration('voxel_yaw_deg'), value_type=float),
                          'landing_aware_floors': ParameterValue(
                              LaunchConfiguration('landing_aware_floors'), value_type=bool)}]),
        Node(package='rviz2', executable='rviz2', output='screen',
             arguments=['-d', os.path.join(share, 'config', 'editor.rviz')]),
    ])
