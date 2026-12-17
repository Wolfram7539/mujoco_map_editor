from pathlib import Path
from setuptools import find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.command.develop import develop

package_name = 'mujoco_map_editor'
data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml', 'README.md', 'MUJOCO.md']),
]
for folder in ('launch', 'config'):
    for path in Path(folder).rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
            data_files.append(('share/' + package_name + '/' + str(path.parent), [str(path)]))


# Generate the module for both copied and editable colcon installations.
def generate_parameters(destination):
    try:
        from generate_parameter_library_py.generate_python_module import run
    except ModuleNotFoundError as error:
        # Standalone Python installation uses the checked-in generated module;
        # only the optional ROS editor needs it at runtime.
        if error.name != 'generate_parameter_library_py':
            raise
        if not (destination / 'editor_parameters.py').is_file():
            raise
        return
    run(str(destination / 'editor_parameters.py'), 'config/editor_parameters.yaml')


class BuildPy(build_py):
    def run(self):
        super().run()
        generate_parameters(Path(self.build_lib) / package_name)


class Develop(develop):
    def run(self):
        if not self.uninstall:
            generate_parameters(Path(package_name))
        super().run()


setup(
    cmdclass={'build_py': BuildPy, 'develop': Develop},
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools', 'numpy', 'scipy', 'PyYAML'],
    extras_require={'gui': ['PyQt5', 'matplotlib'], 'scene_preview': ['matplotlib'], 'mujoco': ['mujoco']},
    tests_require=['pytest'],
    zip_safe=False,
    maintainer='Map editor maintainers',
    maintainer_email='maintainer@example.com',
    description='Unified semantic voxel map and optional MuJoCo scene editor',
    license='MIT',
    entry_points={'console_scripts': [
        'editor = mujoco_map_editor.editor:main',
        'mujoco_editor = mujoco_map_editor.mujoco.editor:main',
        'preview = mujoco_map_editor.mujoco.viewer:main',
        'mujoco-map-editor = mujoco_map_editor.mujoco.editor:main',
        'mujoco-map-preview = mujoco_map_editor.mujoco.viewer:main',
    ]},
)
