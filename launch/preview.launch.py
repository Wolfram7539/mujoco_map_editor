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


def default_scene_path(workspace):
    """Prefer the default export, then an unambiguous relocated copy."""
    maps = workspace / 'maps'
    default = maps / 'mujoco_map' / 'scene.xml'
    if default.is_file():
        return default
    candidates = sorted(path for path in maps.glob('*/scenes/mujoco_map/scene.xml')
                        if path.is_file())
    return candidates[0] if len(candidates) == 1 else default


def generate_launch_description():
    venv = Path.cwd() / '.venv/bin/python'
    return LaunchDescription([
        DeclareLaunchArgument('scene_path', default_value=str(default_scene_path(Path.cwd())),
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
