"""Open an exported environment in the native MuJoCo viewer, without ROS nodes."""
import argparse
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET


def main(argv=None):
    """書き出されたMJCFを検証し、必要ならMuJoCoビューアで表示する。"""
    parser = argparse.ArgumentParser(description='Preview an exported MJCF in MuJoCo')
    parser.add_argument('--scene', required=True)
    parser.add_argument('--check-only', action='store_true', help='Validate without opening a window')
    parser.add_argument('--show-ramps', action='store_true', help='Show group 4 collision ramps')
    args = parser.parse_args(argv)
    try:
        scene = Path(args.scene).expanduser().resolve()
        if not scene.is_file():
            raise ValueError(f'MJCFが見つかりません: {scene}\nエディタで書き出したscene.xmlを指定してください。')
        if ET.parse(scene).getroot().tag != 'mujoco':
            raise ValueError('環境単体のscene.xmlを指定してください。building.xmlはinclude用です。')
        try:
            import mujoco
        except ImportError as exc:
            raise ValueError('MuJoCoを読み込めません。python_executable:=/path/to/.venv/bin/python を指定してください。') from exc
        print(f'Loading: {scene}', flush=True)
        model = mujoco.MjModel.from_xml_path(str(scene))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        print(f'Loaded: {model.ngeom:,} geometries', flush=True)
        if args.check_only:
            return 0
        import mujoco.viewer
        print('マウスで回転・ホイールでズーム。ウィンドウを閉じるかCtrl+Cで終了します。', flush=True)
        # Inspection only: no physics stepping or robot controllers.
        with mujoco.viewer.launch_passive(model, data) as viewer:
            with viewer.lock():
                mujoco.mjv_defaultFreeCamera(model, viewer.cam)
                viewer.opt.geomgroup[4] = int(args.show_ramps)
            while viewer.is_running():
                viewer.sync()
                time.sleep(1/30)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f'MuJoCo preview: {exc}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
