"""Standalone Qt control panel paired with RViz Publish Point."""
import os
import sys
import math
from pathlib import Path
from argparse import Namespace

import numpy as np
from PyQt5 import QtCore, QtWidgets
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Point, PointStamped, TransformStamped
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import StaticTransformBroadcaster

from .editor_parameters import editor
from .model import SemanticMapModel, stair_cloud_alignment_errors
from .point_cloud import POINT_CLOUD_FILTER
from .display_frame import DISPLAY_FRAME, DISPLAY_ORIGIN


def cloud_message(points, frame, stamp):
    msg = PointCloud2()
    msg.header.frame_id, msg.header.stamp = frame, stamp
    msg.height, msg.width = 1, len(points)
    msg.fields = [PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                  for i, name in enumerate(('x', 'y', 'z'))]
    msg.point_step, msg.row_step, msg.is_dense = 12, len(points) * 12, True
    msg.data = np.asarray(points, dtype='<f4').tobytes()
    return msg


class EditorNode(Node):
    def __init__(self, clicked):
        super().__init__('mujoco_map_editor')
        try:
            self.param_listener = editor.ParamListener(self)
            params = self.param_listener.get_params()
        except Exception as exc:
            self.get_logger().error(f'Failed to load parameters: {exc}')
            raise RuntimeError('Failed to load parameters') from exc
        self.model = SemanticMapModel(params.frame_id,
                                      params.voxel_size,
                                      params.voxel_yaw_deg)
        self.model.landing_aware_floors = params.landing_aware_floors
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.voxel_pub = self.create_publisher(PointCloud2, '/semantic_editor/voxels', qos)
        self.marker_pub = self.create_publisher(MarkerArray, '/semantic_editor/annotations', qos)
        self.create_subscription(PointStamped, '/clicked_point', clicked, 10)
        # Isolated static tree for RViz's frame existence check. Never publish
        # a transform between unrelated SLAM/map/odom frames.
        self.display_tf = StaticTransformBroadcaster(self)
        transform = TransformStamped()
        transform.header.frame_id = DISPLAY_ORIGIN
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.child_frame_id = DISPLAY_FRAME
        transform.transform.rotation.w = 1.
        self.display_tf.sendTransform(transform)

    def publish(self, pending=None):
        stamp = self.get_clock().now().to_msg()
        self.voxel_pub.publish(cloud_message(self.model.visible_voxels(),
                                             DISPLAY_FRAME, stamp))
        markers = MarkerArray()
        clear = Marker()
        clear.header.frame_id = DISPLAY_FRAME
        clear.header.stamp = stamp
        clear.pose.orientation.w = 1.
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        marker_id = 1
        colors = {'stair': (1., .35, .05, 1.), 'landing': (.1, 1., .3, 1.),
                  'portal': (.8, .1, 1., 1.), 'keepout': (1., .05, .05, 1.),
                  'safe': (.1, .9, 1., .9), 'floor_keepout': (1., .1, .6, .9),
                  'pending': (1., 1., .1, 1.)}

        def line(points, namespace, color, width=.08, closed=False):
            nonlocal marker_id
            if len(points) < 2:
                return
            marker = Marker(); marker.header.frame_id = DISPLAY_FRAME
            marker.header.stamp = stamp; marker.ns = namespace; marker.id = marker_id
            marker.pose.orientation.w = 1.
            marker_id += 1; marker.type = Marker.LINE_STRIP; marker.action = Marker.ADD
            marker.scale.x = width
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
            values = list(points) + ([points[0]] if closed and points else [])
            for xyz in values:
                point = Point(); point.x, point.y, point.z = map(float, xyz)
                marker.points.append(point)
            markers.markers.append(marker)

        def sphere(xyz, namespace, color, scale=.25):
            nonlocal marker_id
            marker = Marker(); marker.header.frame_id = DISPLAY_FRAME
            marker.header.stamp = stamp; marker.ns = namespace; marker.id = marker_id
            marker_id += 1; marker.type = Marker.SPHERE; marker.action = Marker.ADD
            marker.scale.x = marker.scale.y = marker.scale.z = scale
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, xyz)
            marker.pose.orientation.w = 1.; markers.markers.append(marker)

        for stair in self.model.stairs:
            annotated = stair.get('region', {})
            lower = annotated.get('lower_edge_center', stair['lower_landing'])
            upper = annotated.get('upper_edge_center', stair['upper_landing'])
            dx, dy = upper[0] - lower[0], upper[1] - lower[1]
            length = math.hypot(dx, dy)
            if length > 1e-6:
                nx, ny = -dy / length, dx / length
                half = float(stair['width']) / 2.
                region = [[lower[0] + nx * half, lower[1] + ny * half, lower[2]],
                          [lower[0] - nx * half, lower[1] - ny * half, lower[2]],
                          [upper[0] - nx * half, upper[1] - ny * half, upper[2]],
                          [upper[0] + nx * half, upper[1] + ny * half, upper[2]]]
                line(region, 'stair_regions', colors['stair'], .12, True)
                lower_inset = float(stair.get('floor_keepout_lower_inset', 0.))
                upper_inset = float(stair.get('floor_keepout_upper_inset', 0.))
                ux, uy = dx / length, dy / length
                floor_keepout = [
                    [x + ux * lower_inset, y + uy * lower_inset, z]
                    if index < 2 else [x - ux * upper_inset, y - uy * upper_inset, z]
                    for index, (x, y, z) in enumerate(region)]
                line(floor_keepout, 'stair_floor_keepout',
                     colors['floor_keepout'], .05, True)
                if self.model.robot_footprint_enabled:
                    safe_half = max(0., half - self.model.robot_width / 2. -
                                    self.model.safety_margin)
                    safe = [[lower[0] + nx * safe_half, lower[1] + ny * safe_half, lower[2]],
                            [upper[0] + nx * safe_half, upper[1] + ny * safe_half, upper[2]],
                            [upper[0] - nx * safe_half, upper[1] - ny * safe_half, upper[2]],
                            [lower[0] - nx * safe_half, lower[1] - ny * safe_half, lower[2]]]
                    line(safe, 'robot_safe_corridor', colors['safe'], .05, True)
            line([stair['lower_portal'], stair['lower_landing']],
                 'stair_approaches', colors['stair'], .05)
            line([stair['upper_landing'], stair['upper_portal']],
                 'stair_approaches', colors['stair'], .05)
        for landing in self.model.landings:
            line(landing['vertices'], 'landings', colors['landing'], .10, True)
        for portal in self.model.portals:
            sphere(portal['position'], 'portals', colors['portal'])
        for zone in self.model.keepout_zones:
            line(zone['vertices'], 'keepout_zones', colors['keepout'], .14, True)
        if pending:
            line(pending, 'pending', colors['pending'], .06)
            for point in pending:
                sphere(point, 'pending_points', colors['pending'], .16)
        self.marker_pub.publish(markers)


class EditorWindow(QtWidgets.QMainWindow):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.model = node.model
        self.mode = None
        self.pending = []
        self.scene_window = None
        self.setWindowTitle('MuJoCo Map Editor — 意味地図・NPZ')
        self.resize(640, 940)
        scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True)
        root = QtWidgets.QWidget(); scroll.setWidget(root); self.setCentralWidget(scroll)
        layout = QtWidgets.QVBoxLayout(root)

        file_group = QtWidgets.QGroupBox('1. 点群とボクセル'); file_layout = QtWidgets.QGridLayout(file_group)
        self.map_path = QtWidgets.QLineEdit(node.param_listener.get_params().map_path)
        browse = QtWidgets.QPushButton('点群を選択'); browse.clicked.connect(self.browse)
        load = QtWidgets.QPushButton('読込・ボクセル化'); load.clicked.connect(self.load_map)
        load_semantic = QtWidgets.QPushButton('意味地図を開く'); load_semantic.clicked.connect(self.load_semantic)
        self.voxel_size = QtWidgets.QDoubleSpinBox(); self.voxel_size.setRange(.05, 1.)
        self.voxel_size.setSingleStep(.05); self.voxel_size.setValue(self.model.voxel_size)
        self.voxel_yaw_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.voxel_yaw_slider.setRange(-180, 180)
        self.voxel_yaw_slider.setValue(round(self.model.voxel_yaw_deg))
        self.voxel_yaw = QtWidgets.QDoubleSpinBox(); self.voxel_yaw.setRange(-180., 180.)
        self.voxel_yaw.setDecimals(1); self.voxel_yaw.setSuffix('°')
        self.voxel_yaw.setValue(self.model.voxel_yaw_deg)
        self.voxel_yaw_timer = QtCore.QTimer(self); self.voxel_yaw_timer.setSingleShot(True)
        self.voxel_yaw_timer.timeout.connect(self.apply_voxel_yaw)
        self.voxel_yaw_slider.valueChanged.connect(self.voxel_yaw.setValue)
        self.voxel_yaw.valueChanged.connect(self.schedule_voxel_yaw)
        file_layout.addWidget(self.map_path, 0, 0, 1, 2); file_layout.addWidget(browse, 0, 2)
        file_layout.addWidget(QtWidgets.QLabel('ボクセル寸法 [m]'), 1, 0)
        file_layout.addWidget(self.voxel_size, 1, 1); file_layout.addWidget(load, 1, 2)
        file_layout.addWidget(QtWidgets.QLabel('ボクセル格子のYaw [°]'), 2, 0)
        file_layout.addWidget(self.voxel_yaw_slider, 2, 1)
        file_layout.addWidget(self.voxel_yaw, 2, 2)
        file_layout.addWidget(load_semantic, 3, 0, 1, 3)
        layout.addWidget(file_group)

        filter_group = QtWidgets.QGroupBox('2. 外れ値除去と表示範囲')
        filter_layout = QtWidgets.QGridLayout(filter_group)
        self.cleanup_radius = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.cleanup_radius.setRange(1, 4); self.cleanup_radius.setValue(1)
        self.cleanup_neighbors = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.cleanup_neighbors.setRange(0, 50); self.cleanup_neighbors.setValue(0)
        self.cleanup_radius_label = QtWidgets.QLabel('1 voxel')
        self.cleanup_neighbors_label = QtWidgets.QLabel('0（無効）')
        filter_layout.addWidget(QtWidgets.QLabel('近傍半径'), 0, 0)
        filter_layout.addWidget(self.cleanup_radius, 0, 1)
        filter_layout.addWidget(self.cleanup_radius_label, 0, 2)
        filter_layout.addWidget(QtWidgets.QLabel('必要近傍数'), 1, 0)
        filter_layout.addWidget(self.cleanup_neighbors, 1, 1)
        filter_layout.addWidget(self.cleanup_neighbors_label, 1, 2)
        self.cleanup_result = QtWidgets.QLabel('外れ値除去: 無効')
        filter_layout.addWidget(self.cleanup_result, 2, 0, 1, 3)
        self.cleanup_timer = QtCore.QTimer(self); self.cleanup_timer.setSingleShot(True)
        self.cleanup_timer.timeout.connect(self.apply_cleanup)
        self.cleanup_radius.valueChanged.connect(self.schedule_cleanup)
        self.cleanup_neighbors.valueChanged.connect(self.schedule_cleanup)

        filter_layout.addWidget(QtWidgets.QLabel(
            '表示クリップ（保存ボクセルは削除しません）'), 3, 0, 1, 3)
        self.clip_controls = {}
        for row, axis in enumerate(('x', 'y', 'z'), 4):
            enabled = QtWidgets.QCheckBox(axis.upper())
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal); slider.setRange(0, 1000)
            value = QtWidgets.QDoubleSpinBox(); value.setDecimals(3)
            value.setRange(-1000., 1000.); value.setKeyboardTracking(False)
            reverse = QtWidgets.QCheckBox('反転（以下を隠す）')
            filter_layout.addWidget(enabled, row, 0)
            filter_layout.addWidget(slider, row, 1)
            filter_layout.addWidget(value, row, 2)
            filter_layout.addWidget(reverse, row, 3)
            self.clip_controls[axis] = {'enabled': enabled, 'slider': slider,
                                        'value': value, 'reverse': reverse,
                                        'bounds': (-1., 1.)}
            slider.valueChanged.connect(lambda position, a=axis: self.clip_slider_changed(a, position))
            value.valueChanged.connect(lambda coordinate, a=axis: self.clip_value_changed(a, coordinate))
            enabled.toggled.connect(lambda checked, a=axis: self.clip_setting_changed(a))
            reverse.toggled.connect(lambda checked, a=axis: self.clip_setting_changed(a))
        self.visibility_result = QtWidgets.QLabel('表示ボクセル: 0')
        filter_layout.addWidget(self.visibility_result, 7, 0, 1, 4)
        layout.addWidget(filter_group)

        floor_group = QtWidgets.QGroupBox('3. Floor'); floor_layout = QtWidgets.QVBoxLayout(floor_group)
        self.floor_list = QtWidgets.QListWidget(); floor_layout.addWidget(self.floor_list)
        self.landing_aware_floors = QtWidgets.QCheckBox('踊り場あり: 中間床を1.5階・2.5階として抽出')
        self.landing_aware_floors.setChecked(self.model.landing_aware_floors)
        self.landing_aware_floors.toggled.connect(
            lambda checked: setattr(self.model, 'landing_aware_floors', checked))
        floor_layout.addWidget(self.landing_aware_floors)
        buttons = QtWidgets.QHBoxLayout()
        auto = QtWidgets.QPushButton('床を自動抽出'); auto.clicked.connect(self.auto_floors)
        add = QtWidgets.QPushButton('床を手動追加'); add.clicked.connect(self.add_floor)
        remove = QtWidgets.QPushButton('選択床を削除'); remove.clicked.connect(self.remove_floor)
        for button in (auto, add, remove): buttons.addWidget(button)
        floor_layout.addLayout(buttons); layout.addWidget(floor_group)

        annotation = QtWidgets.QGroupBox('4. 意味情報（RVizのPublish Pointで指定）')
        grid = QtWidgets.QGridLayout(annotation)
        hint = QtWidgets.QLabel(
            'RViz上部の「Publish Point」を選ぶと左クリックで連続指定できます。'
            '視点操作へ戻るときは「Move Camera」を選びます。座標の直接入力も可能です。')
        hint.setWordWrap(True)
        grid.addWidget(hint, 0, 0, 1, 3)
        self.item_id = QtWidgets.QLineEdit('stair_1')
        self.lower_floor = QtWidgets.QComboBox(); self.upper_floor = QtWidgets.QComboBox()
        self.width = QtWidgets.QDoubleSpinBox(); self.width.setRange(.05, 100.); self.width.setValue(1.)
        self.bidirectional = QtWidgets.QCheckBox('双方向'); self.bidirectional.setChecked(True)
        grid.addWidget(QtWidgets.QLabel('ID'), 1, 0); grid.addWidget(self.item_id, 1, 1, 1, 2)
        grid.addWidget(QtWidgets.QLabel('下側floor'), 2, 0); grid.addWidget(self.lower_floor, 2, 1)
        grid.addWidget(QtWidgets.QLabel('上側floor'), 3, 0); grid.addWidget(self.upper_floor, 3, 1)
        grid.addWidget(QtWidgets.QLabel('階段幅 [m]'), 4, 0); grid.addWidget(self.width, 4, 1)
        grid.addWidget(self.bidirectional, 4, 2)
        self.robot_width = QtWidgets.QDoubleSpinBox(); self.robot_width.setRange(.01, 20.)
        self.robot_width.setDecimals(3); self.robot_width.setValue(self.model.robot_width)
        self.robot_length = QtWidgets.QDoubleSpinBox(); self.robot_length.setRange(.01, 20.)
        self.robot_length.setDecimals(3); self.robot_length.setValue(self.model.robot_length)
        self.safety_margin = QtWidgets.QDoubleSpinBox(); self.safety_margin.setRange(0., 5.)
        self.safety_margin.setDecimals(3); self.safety_margin.setValue(self.model.safety_margin)
        footprint_row = QtWidgets.QHBoxLayout()
        for label, widget in (('幅', self.robot_width), ('長さ', self.robot_length),
                              ('安全余白', self.safety_margin)):
            footprint_row.addWidget(QtWidgets.QLabel(label)); footprint_row.addWidget(widget)
            widget.valueChanged.connect(self.update_robot_footprint)
        self.footprint_enabled = QtWidgets.QCheckBox('機体寸法を使用 [m]')
        self.footprint_enabled.setChecked(self.model.robot_footprint_enabled)
        self.footprint_enabled.toggled.connect(self.update_robot_footprint)
        grid.addWidget(self.footprint_enabled, 5, 0)
        for widget in (self.robot_width, self.robot_length, self.safety_margin):
            widget.setEnabled(self.model.robot_footprint_enabled)
        grid.addLayout(footprint_row, 5, 1, 1, 2)
        stair = QtWidgets.QPushButton('階段領域を4点で追加'); stair.clicked.connect(self.start_stair)
        landing = QtWidgets.QPushButton('踊り場ポリゴン開始'); landing.clicked.connect(self.start_landing)
        keepout = QtWidgets.QPushButton('侵入不可ポリゴン開始'); keepout.clicked.connect(self.start_keepout)
        finish = QtWidgets.QPushButton('ポリゴン確定'); finish.clicked.connect(self.finish_polygon)
        portal = QtWidgets.QPushButton('ポータルを1点で追加'); portal.clicked.connect(self.start_portal)
        undo = QtWidgets.QPushButton('Undo'); undo.clicked.connect(self.undo)
        grid.addWidget(stair, 6, 0, 1, 3); grid.addWidget(landing, 7, 0, 1, 2)
        grid.addWidget(finish, 7, 2); grid.addWidget(keepout, 8, 0, 1, 2)
        grid.addWidget(portal, 9, 0, 1, 2); grid.addWidget(undo, 9, 2)
        coordinate_row = QtWidgets.QHBoxLayout()
        self.manual_coordinates = []
        for name in ('X', 'Y', 'Z'):
            coordinate_row.addWidget(QtWidgets.QLabel(name))
            value = QtWidgets.QDoubleSpinBox(); value.setRange(-1000., 1000.)
            value.setDecimals(3); value.setSingleStep(.1); value.setKeyboardTracking(False)
            self.manual_coordinates.append(value); coordinate_row.addWidget(value)
        manual_add = QtWidgets.QPushButton('入力座標を追加')
        manual_add.clicked.connect(self.add_manual_point); coordinate_row.addWidget(manual_add)
        grid.addLayout(coordinate_row, 10, 0, 1, 3)
        self.pending_label = QtWidgets.QLabel('入力点: 0')
        grid.addWidget(self.pending_label, 11, 0, 1, 3)
        self.annotation_list = QtWidgets.QListWidget()
        self.annotation_list.currentItemChanged.connect(self.select_annotation)
        remove_annotation = QtWidgets.QPushButton('選択した意味情報を削除')
        remove_annotation.clicked.connect(self.remove_annotation)
        grid.addWidget(self.annotation_list, 12, 0, 1, 3)
        grid.addWidget(remove_annotation, 13, 0, 1, 3)
        layout.addWidget(annotation)

        clearance_group = QtWidgets.QGroupBox('5. 壁・階段端の床経路回避範囲')
        clearance_layout = QtWidgets.QGridLayout(clearance_group)
        self.wall_keepout_radius = QtWidgets.QDoubleSpinBox()
        self.wall_keepout_radius.setRange(0., 2.)
        self.wall_keepout_radius.setDecimals(2)
        self.wall_keepout_radius.setSingleStep(.05)
        self.wall_keepout_radius.setSuffix(' m')
        self.wall_keepout_radius.setValue(self.model.static_wall_keepout_radius)
        self.wall_keepout_radius.valueChanged.connect(self.update_wall_keepout)
        clearance_layout.addWidget(QtWidgets.QLabel('地図上の壁からの回避距離（全階共通）'), 0, 0)
        clearance_layout.addWidget(self.wall_keepout_radius, 0, 1)
        self.lower_floor_inset = QtWidgets.QDoubleSpinBox()
        self.upper_floor_inset = QtWidgets.QDoubleSpinBox()
        for control in (self.lower_floor_inset, self.upper_floor_inset):
            control.setRange(0., 10.)
            control.setDecimals(2)
            control.setSingleStep(.05)
            control.setSuffix(' m')
        clearance_layout.addWidget(QtWidgets.QLabel('階段下端の平坦部'), 1, 0)
        clearance_layout.addWidget(self.lower_floor_inset, 1, 1)
        clearance_layout.addWidget(QtWidgets.QLabel('階段上端の平坦部'), 2, 0)
        clearance_layout.addWidget(self.upper_floor_inset, 2, 1)
        apply_insets = QtWidgets.QPushButton('選択階段に適用')
        apply_insets.clicked.connect(self.apply_stair_floor_insets)
        clearance_layout.addWidget(apply_insets, 3, 0, 1, 2)
        clearance_hint = QtWidgets.QLabel(
            '4点で階段を追加するときは上の値を使用します。既存階段は一覧で選び、'
            '値を変更して「選択階段に適用」を押してください。桃色の枠が床経路の侵入不可範囲です。')
        clearance_hint.setWordWrap(True)
        clearance_layout.addWidget(clearance_hint, 4, 0, 1, 2)
        layout.addWidget(clearance_group)

        save_group = QtWidgets.QGroupBox('6. 検証と保存'); save_layout = QtWidgets.QGridLayout(save_group)
        self.output = QtWidgets.QLineEdit(node.param_listener.get_params().output_directory
                                          or str(Path('maps/semantic_map').resolve()))
        output_browse = QtWidgets.QPushButton('保存先'); output_browse.clicked.connect(self.browse_output)
        validate = QtWidgets.QPushButton('検証'); validate.clicked.connect(self.validate)
        save = QtWidgets.QPushButton('意味地図・NPZを保存'); save.clicked.connect(self.save)
        self.generate_mujoco = QtWidgets.QCheckBox('保存後にMuJoCoマップ生成（オプション）')
        self.generate_mujoco.setChecked(False)
        self.smooth_floor = QtWidgets.QCheckBox('NPZの床支持面を平滑化（MuJoCoと共通処理）')
        self.smooth_floor.setChecked(True)
        self.floor_strength = QtWidgets.QDoubleSpinBox()
        self.floor_strength.setRange(0., 10.)
        self.floor_strength.setSingleStep(.1)
        self.floor_strength.setValue(1.)
        self.inferred_floor = QtWidgets.QCheckBox('床の未観測・補完領域も支持面に含める（要現地確認）')
        self.inferred_floor.setChecked(False)
        self.smooth_floor.toggled.connect(self.floor_strength.setEnabled)
        self.smooth_floor.toggled.connect(self.inferred_floor.setEnabled)
        save_layout.addWidget(self.smooth_floor, 2, 0, 1, 3)
        save_layout.addWidget(QtWidgets.QLabel('床平滑化強度'), 3, 0, 1, 2)
        save_layout.addWidget(self.floor_strength, 3, 2)
        save_layout.addWidget(self.inferred_floor, 4, 0, 1, 3)
        save_layout.addWidget(self.generate_mujoco, 5, 0, 1, 3)
        output_hint = QtWidgets.QLabel(
            '通常は semantic_map.yaml / voxel_map.npz / preview.pcd を保存します。'
            'オプション有効時はPCDと意味地図からMuJoCoの形状を調整・プレビューできます。')
        output_hint.setWordWrap(True)
        save_layout.addWidget(output_hint, 6, 0, 1, 3)
        save_layout.addWidget(self.output, 0, 0, 1, 2); save_layout.addWidget(output_browse, 0, 2)
        save_layout.addWidget(validate, 1, 0); save_layout.addWidget(save, 1, 1, 1, 2)
        layout.addWidget(save_group)
        self.status = QtWidgets.QPlainTextEdit(); self.status.setReadOnly(True)
        layout.addWidget(self.status, 1)
        self.exit_button = QtWidgets.QPushButton('終了')
        self.exit_button.clicked.connect(self.close)
        self.statusBar().addPermanentWidget(self.exit_button)
        self.configure_filter_controls()
        self.log('点群を読み込み、床を確認してから意味情報を設定してください。')

    def closeEvent(self, event):
        answer = QtWidgets.QMessageBox.question(
            self, '終了確認', '未保存の変更は失われます。エディタを終了しますか？',
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No)
        if answer != QtWidgets.QMessageBox.Yes:
            event.ignore()
            return
        if self.scene_window is not None and not self.scene_window.close():
            event.ignore()
            return
        self.voxel_yaw_timer.stop()
        self.cleanup_timer.stop()
        event.accept()

    def log(self, text):
        self.status.appendPlainText(str(text))

    def browse(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '点群を選択', '', POINT_CLOUD_FILTER)
        if path: self.map_path.setText(path)

    def browse_output(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, '保存先を選択')
        if path: self.output.setText(path)

    def load_map(self):
        try:
            had_annotations = any((self.model.floors, self.model.stairs, self.model.landings,
                                   self.model.portals, self.model.keepout_zones))
            if had_annotations:
                answer = QtWidgets.QMessageBox.question(
                    self, '点群の再読込',
                    '別の点群を読み込むと現在の床・階段などの注釈がリセットされます。続行しますか？',
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No)
                if answer != QtWidgets.QMessageBox.Yes:
                    return
            self.voxel_yaw_timer.stop()
            self.cleanup_timer.stop()
            self.model.voxel_size = self.voxel_size.value()
            self.model.voxel_yaw_deg = self.voxel_yaw.value()
            source, voxels = self.model.load_point_cloud(self.map_path.text())
            self.sync_robot_footprint()
            self.sync_floor_support_options()
            self.configure_filter_controls(reset_clip_thresholds=True)
            self.mode, self.pending = None, []
            self.update_pending_label()
            self.refresh_floors(); self.refresh_annotations()
            self.node.publish(); self.update_visibility_result()
            self.log(f'読込完了: {source:,}点 → {voxels:,}ボクセル')
            if had_annotations and not any((self.model.floors, self.model.stairs,
                                            self.model.landings, self.model.portals,
                                            self.model.keepout_zones)):
                self.log('別の点群のため、旧地図の注釈をリセットしました。')
        except Exception as error:
            self.log('ERROR: ' + str(error))

    def load_semantic(self):
        initial = self.node.param_listener.get_params().semantic_map_path
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, '意味地図を選択', initial, 'Semantic map (semantic_map.yaml *.yaml)')
        if not path:
            return
        self.open_semantic_path(path)

    def open_semantic_path(self, path, output=None):
        """Use the opened project, not the launch defaults, for subsequent actions."""
        try:
            self.voxel_yaw_timer.stop()
            self.cleanup_timer.stop()
            count = self.model.load_semantic(path)
            self.mode, self.pending = None, []
            self.update_pending_label()
            self.map_path.setText(str(self.model.source_path or ''))
            self.output.setText(str(output or Path(path).expanduser().resolve().parent))
            self.sync_floor_support_options()
            self.voxel_size.setValue(self.model.voxel_size)
            self.sync_voxel_yaw()
            self.sync_robot_footprint()
            self.sync_wall_keepout()
            self.landing_aware_floors.setChecked(self.model.landing_aware_floors)
            self.configure_filter_controls()
            self.refresh_floors(); self.refresh_annotations(); self.node.publish()
            self.update_visibility_result()
            self.log(f'意味地図を読み込みました: {count:,}ボクセル')
            if not self.model.source_path:
                self.log('WARNING: 元の点群の参照先が見つかりません。NPZを表示しています。')
            for error in stair_cloud_alignment_errors(self.model.voxels, self.model.stairs):
                self.log('ERROR: ' + error)
        except Exception as error:
            self.log('ERROR: ' + str(error))

    def configure_filter_controls(self, reset_clip_thresholds=False):
        """Synchronize sliders with model settings and the current map bounds."""
        blockers = [QtCore.QSignalBlocker(self.cleanup_radius),
                    QtCore.QSignalBlocker(self.cleanup_neighbors)]
        self.cleanup_radius.setValue(self.model.cleanup_radius)
        self.cleanup_neighbors.setValue(self.model.cleanup_min_neighbors)
        self.cleanup_radius_label.setText(f'{self.model.cleanup_radius} voxel')
        neighbors = self.model.cleanup_min_neighbors
        self.cleanup_neighbors_label.setText(str(neighbors) if neighbors else '0（無効）')

        points = self.model.base_voxels
        for index, axis in enumerate(('x', 'y', 'z')):
            controls = self.clip_controls[axis]
            blockers.extend(QtCore.QSignalBlocker(controls[name])
                            for name in ('enabled', 'slider', 'value', 'reverse'))
            if len(points):
                padding = max(self.model.voxel_size * .5, .001)
                low = float(points[:, index].min()) - padding
                high = float(points[:, index].max()) + padding
            else:
                low, high = -1., 1.
            if high <= low:
                high = low + .001
            controls['bounds'] = (low, high)
            controls['value'].setRange(low, high)
            setting = self.model.clip_axes[axis]
            threshold = high if reset_clip_thresholds else float(setting['threshold'])
            threshold = min(max(threshold, low), high)
            controls['value'].setValue(threshold)
            controls['slider'].setValue(round(1000 * (threshold - low) / (high - low)))
            controls['enabled'].setChecked(bool(setting['enabled']))
            controls['reverse'].setChecked(not bool(setting['hide_above']))
            self.model.set_clip(axis, setting['enabled'], threshold, setting['hide_above'])
        del blockers
        removed = len(self.model.base_voxels) - len(self.model.voxels)
        self.cleanup_result.setText(
            f'外れ値除去: {removed:,}削除 / {len(self.model.voxels):,}残存'
            if neighbors else '外れ値除去: 無効')
        self.update_visibility_result()

    def sync_voxel_yaw(self):
        slider_blocker = QtCore.QSignalBlocker(self.voxel_yaw_slider)
        spin_blocker = QtCore.QSignalBlocker(self.voxel_yaw)
        self.voxel_yaw_slider.setValue(round(self.model.voxel_yaw_deg))
        self.voxel_yaw.setValue(self.model.voxel_yaw_deg)
        del slider_blocker, spin_blocker

    def schedule_voxel_yaw(self, angle):
        blocker = QtCore.QSignalBlocker(self.voxel_yaw_slider)
        self.voxel_yaw_slider.setValue(round(angle))
        del blocker
        self.voxel_yaw_timer.start(180)

    def apply_voxel_yaw(self):
        try:
            self.model.set_voxel_yaw(self.voxel_yaw.value())
            self.configure_filter_controls()
            self.node.publish(self.pending)
            self.log(f'ボクセル格子Yaw: {self.model.voxel_yaw_deg:.1f}°'
                     '（地図・注釈の座標は変更しません）')
        except Exception as error:
            self.log('ERROR: ' + str(error))

    def schedule_cleanup(self):
        radius, neighbors = self.cleanup_radius.value(), self.cleanup_neighbors.value()
        self.cleanup_radius_label.setText(f'{radius} voxel')
        self.cleanup_neighbors_label.setText(str(neighbors) if neighbors else '0（無効）')
        self.cleanup_timer.start(180)

    def apply_cleanup(self):
        try:
            removed = self.model.set_cleanup(self.cleanup_radius.value(),
                                             self.cleanup_neighbors.value())
            if self.model.cleanup_min_neighbors:
                self.cleanup_result.setText(
                    f'外れ値除去: {removed:,}削除 / {len(self.model.voxels):,}残存')
            else:
                self.cleanup_result.setText('外れ値除去: 無効')
            self.node.publish(self.pending)
            self.update_visibility_result()
        except Exception as error:
            self.log('ERROR: ' + str(error))

    def clip_slider_changed(self, axis, position):
        controls = self.clip_controls[axis]
        low, high = controls['bounds']
        coordinate = low + (high - low) * position / 1000.
        blocker = QtCore.QSignalBlocker(controls['value'])
        controls['value'].setValue(coordinate)
        del blocker
        self.clip_setting_changed(axis)

    def clip_value_changed(self, axis, coordinate):
        controls = self.clip_controls[axis]
        low, high = controls['bounds']
        position = round(1000 * (coordinate - low) / (high - low))
        blocker = QtCore.QSignalBlocker(controls['slider'])
        controls['slider'].setValue(min(1000, max(0, position)))
        del blocker
        self.clip_setting_changed(axis)

    def clip_setting_changed(self, axis):
        controls = self.clip_controls[axis]
        self.model.set_clip(axis, controls['enabled'].isChecked(),
                            controls['value'].value(),
                            hide_above=not controls['reverse'].isChecked())
        self.node.publish(self.pending)
        self.update_visibility_result()

    def update_visibility_result(self):
        visible = len(self.model.visible_voxels())
        self.visibility_result.setText(
            f'表示ボクセル: {visible:,} / 清掃後 {len(self.model.voxels):,}'
            f' / 元 {len(self.model.base_voxels):,}')

    def refresh_floors(self):
        self.floor_list.clear(); self.lower_floor.clear(); self.upper_floor.clear()
        for floor in self.model.floors:
            label = f'{floor["id"]}: z={floor["elevation"]:.3f} ± {floor["height_tolerance"]:.2f}'
            self.floor_list.addItem(label); self.lower_floor.addItem(floor['id']); self.upper_floor.addItem(floor['id'])
        if self.upper_floor.count() > 1: self.upper_floor.setCurrentIndex(1)

    def refresh_annotations(self):
        self.annotation_list.clear()
        labels = {'stairs': '階段', 'landings': '踊り場', 'portals': 'ポータル',
                  'keepout_zones': '侵入不可'}
        for collection in ('stairs', 'landings', 'portals', 'keepout_zones'):
            for item in getattr(self.model, collection):
                widget = QtWidgets.QListWidgetItem(f'{labels[collection]}: {item["id"]}')
                widget.setData(QtCore.Qt.UserRole, (collection, item['id']))
                self.annotation_list.addItem(widget)

    def select_annotation(self, item, _previous):
        if item is None:
            return
        collection, item_id = item.data(QtCore.Qt.UserRole)
        if collection != 'stairs':
            return
        stair = next((stair for stair in self.model.stairs
                      if stair['id'] == item_id), None)
        if stair is not None:
            self.lower_floor_inset.setValue(float(
                stair.get('floor_keepout_lower_inset', 0.)))
            self.upper_floor_inset.setValue(float(
                stair.get('floor_keepout_upper_inset', 0.)))

    def update_wall_keepout(self, radius):
        self.model.set_static_wall_keepout_radius(radius)

    def sync_wall_keepout(self):
        blocker = QtCore.QSignalBlocker(self.wall_keepout_radius)
        self.wall_keepout_radius.setValue(self.model.static_wall_keepout_radius)
        del blocker

    def apply_stair_floor_insets(self):
        item = self.annotation_list.currentItem()
        if item is None or item.data(QtCore.Qt.UserRole)[0] != 'stairs':
            self.log('ERROR: 階段一覧から対象を選択してください。')
            return
        stair_id = item.data(QtCore.Qt.UserRole)[1]
        try:
            self.model.set_stair_floor_keepout(
                stair_id, self.lower_floor_inset.value(),
                self.upper_floor_inset.value())
            self.node.publish(self.pending)
            self.log(f'{stair_id}: 階段端の平坦部を更新しました。')
        except ValueError as error:
            self.log('ERROR: ' + str(error))

    def remove_annotation(self):
        item = self.annotation_list.currentItem()
        if item and self.model.remove_annotation(*item.data(QtCore.Qt.UserRole)):
            self.refresh_annotations(); self.node.publish(); self.log('選択した意味情報を削除しました。')

    def auto_floors(self):
        try:
            floors = self.model.auto_detect_floors(self.landing_aware_floors.isChecked())
            self.refresh_floors()
            self.log(f'床候補を{len(floors)}層抽出しました。高さを確認してください。')
        except Exception as error:
            self.log('ERROR: 床の自動抽出に失敗しました: ' + str(error))

    def add_floor(self):
        floor_id, ok = QtWidgets.QInputDialog.getText(self, 'Floor ID', 'ID')
        if not ok or not floor_id: return
        height, ok = QtWidgets.QInputDialog.getDouble(self, '床面高さ', 'z [m]', decimals=3)
        if ok:
            try: self.model.add_floor(floor_id, height); self.refresh_floors()
            except ValueError as error: self.log('ERROR: ' + str(error))

    def remove_floor(self):
        row = self.floor_list.currentRow()
        if row >= 0: self.model.floors.pop(row); self.refresh_floors()

    def start_stair(self):
        if self.lower_floor.count() < 2:
            self.log('ERROR: 先に2つ以上のfloorを設定してください。'); return
        self.mode, self.pending = 'stair', []
        self.update_pending_label()
        self.log('階段領域: ①下側進入基準 ②下端中央 ③上端中央 ④上側退出基準をクリック。指定点列そのものは走行経路になりません。')

    def start_landing(self):
        if not self.lower_floor.currentText(): return
        self.mode, self.pending = 'landing', []
        self.update_pending_label()
        self.log('踊り場: 外周を3点以上クリックし、「ポリゴン確定」を押してください。')

    def start_keepout(self):
        if not self.lower_floor.currentText(): return
        self.mode, self.pending = 'keepout', []
        self.update_pending_label()
        self.log('侵入不可領域: 外周を3点以上クリックし、「ポリゴン確定」を押してください。')

    def finish_polygon(self):
        if self.mode not in ('landing', 'keepout'): return
        try:
            if self.mode == 'landing':
                self.model.add_landing(self.item_id.text(), self.lower_floor.currentText(),
                                       self.pending)
                label = '踊り場'
            else:
                self.model.add_keepout(self.item_id.text(), self.lower_floor.currentText(),
                                       self.pending)
                label = '侵入不可領域'
            self.mode, self.pending = None, []
            self.update_pending_label()
            self.refresh_annotations(); self.node.publish(); self.log(f'{label}を追加しました。')
        except ValueError as error: self.log('ERROR: ' + str(error))

    def start_portal(self):
        self.mode, self.pending = 'portal', []
        self.update_pending_label()
        self.log('ポータル位置を1点クリックしてください。')

    def add_manual_point(self):
        message = PointStamped()
        message.header.frame_id = self.model.frame_id
        values = [value.value() for value in self.manual_coordinates]
        message.point.x, message.point.y, message.point.z = values
        self.on_point(message)

    def update_pending_label(self):
        target = {'stair': ' / 4', 'landing': ' / 3点以上',
                  'keepout': ' / 3点以上', 'portal': ' / 1'}.get(self.mode, '')
        self.pending_label.setText(f'入力点: {len(self.pending)}{target}')

    def update_robot_footprint(self):
        enabled = self.footprint_enabled.isChecked()
        if enabled:
            self.model.set_robot_footprint(self.robot_width.value(),
                                           self.robot_length.value(),
                                           self.safety_margin.value())
        else:
            self.model.robot_footprint_enabled = False
        for widget in (self.robot_width, self.robot_length, self.safety_margin):
            widget.setEnabled(enabled)
        self.node.publish(self.pending)

    def sync_robot_footprint(self):
        widgets = (self.robot_width, self.robot_length, self.safety_margin)
        blockers = [QtCore.QSignalBlocker(widget) for widget in
                    (*widgets, self.footprint_enabled)]
        self.footprint_enabled.setChecked(self.model.robot_footprint_enabled)
        self.robot_width.setValue(self.model.robot_width)
        self.robot_length.setValue(self.model.robot_length)
        self.safety_margin.setValue(self.model.safety_margin)
        for widget in widgets:
            widget.setEnabled(self.model.robot_footprint_enabled)
        del blockers

    def on_point(self, msg):
        if msg.header.frame_id and msg.header.frame_id not in (DISPLAY_FRAME, self.model.frame_id):
            self.log(f'ERROR: clicked_pointのframeは{msg.header.frame_id}、'
                     f'必要なのは{DISPLAY_FRAME}または{self.model.frame_id}です。')
            return
        point = [msg.point.x, msg.point.y, msg.point.z]
        if not self.mode:
            self.log(f'点 ({point[0]:.2f}, {point[1]:.2f}, {point[2]:.2f})。先に編集モードを選択してください。')
            return
        self.pending.append(point); self.update_pending_label(); self.node.publish(self.pending)
        if self.mode == 'stair' and len(self.pending) == 4:
            try:
                self.model.add_stair(self.item_id.text(), self.lower_floor.currentText(),
                    self.upper_floor.currentText(), self.pending, self.width.value(),
                    self.bidirectional.isChecked(),
                    floor_keepout_lower_inset=self.lower_floor_inset.value(),
                    floor_keepout_upper_inset=self.upper_floor_inset.value())
                self.log('階段を追加しました。'); self.mode, self.pending = None, []
                self.update_pending_label()
                self.refresh_annotations(); self.node.publish()
            except ValueError as error: self.log('ERROR: ' + str(error))
        elif self.mode == 'portal':
            self.model.add_portal(self.item_id.text(), self.lower_floor.currentText(), point)
            self.log('ポータルを追加しました。'); self.mode, self.pending = None, []
            self.update_pending_label()
            self.refresh_annotations(); self.node.publish()

    def undo(self):
        if self.pending:
            self.pending.pop(); self.update_pending_label()
            self.node.publish(self.pending); self.log('最後の入力点を取り消しました。')
        elif self.model.undo_annotation():
            self.refresh_annotations(); self.node.publish(); self.log('最後の意味情報を取り消しました。')

    def validate(self):
        errors, warnings = self.model.validate()
        self.log('検証結果: ' + ('OK' if not errors else f'ERROR {len(errors)}件'))
        for value in errors: self.log('  ERROR: ' + value)
        for value in warnings: self.log('  WARNING: ' + value)

    def open_mujoco_editor(self, path):
        # Optional dependencies are loaded only after the base map is saved.
        # Both editors share a single QApplication; the PCD reference is editable.
        try:
            from mujoco_map_editor.mujoco.editor import create_editor
            args = Namespace(project=str(path), pcd=None, yaml=None,
                             output=str(path / 'mujoco'), auto_tune=False,
                             cell_size=None, include_inferred_floor=self.inferred_floor.isChecked())
            self.scene_window = create_editor(args, parent=self)
            self.scene_window.destroyed.connect(self.scene_editor_closed)
            self.scene_window.show()
            self.log(f'MuJoCo出力先: {path / "mujoco"}')
        except Exception as error:
            self.log('MuJoCoオプションを開けませんでした（意味地図は保存済み）: ' + str(error))
            QtWidgets.QMessageBox.warning(
                self, 'MuJoCoオプション', '意味地図・NPZは保存済みです。\n'
                'PCDの参照先とMatplotlibの導入状況を確認してください。\n' + str(error))

    def sync_floor_support_options(self):
        options = self.model.floor_support_options
        self.smooth_floor.setChecked(options.get('enabled', True))
        self.inferred_floor.setChecked(options.get('allow_inferred', False))
        self.floor_strength.setValue(options.get('settings', {}).get('floor_smoothing', 1.))
        self.floor_strength.setEnabled(self.smooth_floor.isChecked())
        self.inferred_floor.setEnabled(self.smooth_floor.isChecked())

    def scene_support_updated(self, project):
        self.model.read_floor_support_options(Path(project) / 'voxel_map.npz')
        self.sync_floor_support_options()

    def scene_editor_closed(self, *unused):
        self.scene_window = None

    def save(self):
        try:
            if self.voxel_yaw_timer.isActive():
                self.voxel_yaw_timer.stop()
                self.apply_voxel_yaw()
            if self.cleanup_timer.isActive():
                self.cleanup_timer.stop()
                self.apply_cleanup()
            path, warnings = self.model.save(self.output.text(), smooth_floor=self.smooth_floor.isChecked(),
                                             allow_inferred=self.inferred_floor.isChecked(),
                                             strength=self.floor_strength.value())
            self.log(f'意味地図・NPZを保存しました: {path}')
            for value in warnings: self.log('  WARNING: ' + value)
            if self.generate_mujoco.isChecked():
                self.open_mujoco_editor(path)
            elif (path / 'mujoco' / 'editor.yaml').is_file():
                self.log('既存のMuJoCoシーンは更新していません。必要ならオプションを有効にして再生成してください。')
        except Exception as error:
            self.log('ERROR: ' + str(error))


def main(args=None):
    rclpy.init(args=args)
    application = QtWidgets.QApplication(sys.argv)
    holder = {}
    node = EditorNode(lambda msg: holder['window'].on_point(msg))
    window = EditorWindow(node); holder['window'] = window
    params = node.param_listener.get_params()
    initial = params.map_path
    semantic = params.semantic_map_path
    if semantic and os.path.exists(semantic):
        window.open_semantic_path(semantic, params.output_directory or None)
    elif initial and os.path.exists(initial):
        window.load_map(); window.auto_floors()
    # Publish even when starting with no selected cloud so transient-local
    # subscribers receive an initialized empty map and clear marker.
    node.publish()
    timer = QtCore.QTimer(); timer.timeout.connect(lambda: rclpy.spin_once(node, timeout_sec=0.))
    timer.start(20); window.show()
    result = application.exec_()
    node.destroy_node()
    if rclpy.ok(): rclpy.shutdown()
    raise SystemExit(result)


if __name__ == '__main__':
    main()
