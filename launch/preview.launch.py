"""View exported scene.xml using the workspace MuJoCo Python environment."""
from pathlib import Path
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackagePrefix


def start_viewer(context):
    command = [LaunchConfiguration('python_executable'),
               PathJoinSubstitution([FindPackagePrefix('mujoco_map_editor'), 'lib',
                                     'mujoco_map_editor', 'preview']),
               '--scene', LaunchConfiguration('scene_path')]
    for argument, flag in [('check_only', '--check-only'), ('show_ramps', '--show-ramps')]:
        if LaunchConfiguration(argument).perform(context).lower() == 'true':
            command.append(flag)
    return [ExecuteProcess(cmd=command, output='screen')]


def generate_launch_description():
    venv = Path.cwd() / '.venv/bin/python'
    return LaunchDescription([
        DeclareLaunchArgument('scene_path', default_value=str(Path.cwd()/'maps/mujoco_map/scene.xml'),
                              description='Exported standalone scene.xml (not building.xml)'),
        DeclareLaunchArgument('python_executable', default_value=str(venv) if venv.is_file() else sys.executable,
                              description='Python interpreter with mujoco installed'),
        DeclareLaunchArgument('show_ramps', default_value='false', choices=['true', 'false'],
                              description='Show LiDAR-invisible collision ramps (geom group 4)'),
        DeclareLaunchArgument('check_only', default_value='false', choices=['true', 'false'],
                              description='Validate MJCF without opening a window'),
        DeclareLaunchArgument('software_rendering', default_value='false', choices=['true', 'false'],
                              description='Use Mesa software OpenGL'),
        SetEnvironmentVariable('LIBGL_ALWAYS_SOFTWARE', '1',
                               condition=IfCondition(LaunchConfiguration('software_rendering'))),
        OpaqueFunction(function=start_viewer),
    ])
