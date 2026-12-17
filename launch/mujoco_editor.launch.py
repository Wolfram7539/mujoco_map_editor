from pathlib import Path
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.substitutions import FindPackagePrefix
from launch.substitutions import PathJoinSubstitution


def start_editor(context):
    command = [LaunchConfiguration('python_executable'),
               PathJoinSubstitution([FindPackagePrefix('mujoco_map_editor'), 'lib',
                                     'mujoco_map_editor', 'mujoco_editor'])]
    for name in ('project', 'pcd', 'yaml', 'output'):
        value = LaunchConfiguration(name).perform(context)
        if value:
            command.extend(['--' + name, value])
    if LaunchConfiguration('auto_tune').perform(context).lower() == 'true':
        command.append('--auto-tune')
    return [ExecuteProcess(cmd=command, output='screen')]


def generate_launch_description():
    workspace_python = Path.cwd() / '.venv/bin/python'
    return LaunchDescription([
        DeclareLaunchArgument('project', default_value='',
                              description='Saved map directory; pcd overrides its cloud; do not combine with yaml'),
        DeclareLaunchArgument('pcd', default_value='',
                              description='Input point cloud (PCD, PLY, XYZ or CSV); leave empty to choose it in the editor'),
        DeclareLaunchArgument('yaml', default_value='',
                              description='Semantic map YAML or saved editor.yaml'),
        DeclareLaunchArgument('output', default_value='',
                              description='Directory for scene.xml, building.xml and editor.yaml'),
        DeclareLaunchArgument('python_executable',
                              default_value=str(workspace_python) if workspace_python.is_file() else sys.executable,
                              description='Python interpreter with the editor dependencies installed'),
        DeclareLaunchArgument('auto_tune', default_value='false', choices=['true', 'false'],
                              description='Re-estimate reconstruction settings from the point cloud'),
        OpaqueFunction(function=start_editor),
    ])
