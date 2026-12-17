"""RViz visualization coordinates are independent of the exported map frame."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('rclpy')
pytest.importorskip('PyQt5')
pytest.importorskip('tf2_ros')
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PointStamped
from visualization_msgs.msg import Marker

from mujoco_map_editor.display_frame import DISPLAY_FRAME
from mujoco_map_editor.editor import EditorNode, EditorWindow
from mujoco_map_editor.model import SemanticMapModel


def test_publish_uses_stable_frame_and_valid_markers():
    model = SemanticMapModel('map')
    model.voxels = np.array([[1., 2., 3.]], dtype=np.float32)
    clouds, markers = [], []
    node = SimpleNamespace(
        model=model, get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=123))),
        voxel_pub=SimpleNamespace(publish=clouds.append),
        marker_pub=SimpleNamespace(publish=markers.append),
    )
    # Initial display and a switch from a modern to an old semantic map.
    for frame in ('map', 'odom', 'custom_world'):
        model.frame_id = frame
        EditorNode.publish(node, pending=[[1., 2., 3.]])
        assert clouds[-1].header.frame_id == DISPLAY_FRAME
        assert np.frombuffer(clouds[-1].data, dtype='<f4').tolist() == [1., 2., 3.]
        assert model.document()['frame_id'] == frame
        items = markers[-1].markers
        assert items[0].action == Marker.DELETEALL
        assert all(m.header.frame_id == DISPLAY_FRAME for m in items)
        assert all(m.pose.orientation.w == 1. for m in items)
        assert len(items) == 2
        assert items[1].type == Marker.SPHERE
    EditorNode.publish(node, pending=[[1., 2., 3.], [2., 3., 4.]])
    assert any(m.type == Marker.LINE_STRIP and len(m.points) == 2
               for m in markers[-1].markers)


def test_clicked_point_accepts_view_and_saved_frames_only():
    messages = []
    window = SimpleNamespace(model=SemanticMapModel('odom'), mode=None, log=messages.append)
    for frame in (DISPLAY_FRAME, 'odom', 'unrelated_frame'):
        msg = PointStamped()
        msg.header.frame_id = frame
        msg.point.x = 1.
        EditorWindow.on_point(window, msg)
    assert not messages[0].startswith('ERROR')
    assert not messages[1].startswith('ERROR')
    assert messages[2].startswith('ERROR')
