"""Desktop editor and headless exporter."""
import argparse
import os
from pathlib import Path
import sys
from dataclasses import replace
import numpy as np
import yaml

from mujoco_map_editor.point_cloud import PCD_FILE_FILTER
from .model import Settings, MODES, load_inputs, load_project_inputs, project_cloud_path, reconstruct, export
from .tuning import auto_tune
from .view import zoom_axes


def scene_source_reference(source, output, project=None):
    """Use a portable relative reference for cloud files inside the project."""
    source = Path(source).resolve()
    if project and source.is_relative_to(Path(project).resolve()):
        return os.path.relpath(source, Path(output).resolve())
    return str(source)


def main(argv=None):
    """引数に応じてGUIエディタまたは画面なしのMJCF出力を実行する。"""
    parser = argparse.ArgumentParser(description='Point cloud / YAML → MuJoCo environment editor')
    parser.add_argument('--pcd', '--point-cloud', help='Input point cloud (PCD, PLY, XYZ or CSV)')
    parser.add_argument('--yaml')
    parser.add_argument('--project', help='Saved map directory (semantic_map.yaml and referenced PCD; --pcd can override)')
    parser.add_argument('--output')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--update-npz', action='store_true', help='Update the project floor support using generated floor surfaces')
    parser.add_argument('--include-inferred-floor', action='store_true', help='Include reconstructed unobserved floor in NPZ (verify on site)')
    parser.add_argument('--auto-tune', action='store_true', help='点群からパラメータを推定')
    parser.add_argument('--cell-size', type=float, help='生成格子の1セルの幅 [m]（例: 0.1）')
    args = parser.parse_args(argv)
    if args.project and args.yaml:
        parser.error('--project cannot be combined with --yaml; --pcd may override the cloud')
    if args.update_npz and not args.project:
        parser.error('--update-npz requires --project')
    args.output = args.output or (str(Path(args.project) / 'mujoco') if args.project else 'maps/mujoco_map')
    if args.headless:
        points, metadata, settings, source = (
            load_project_inputs(args.project, args.pcd) if args.project else load_inputs(args.pcd, args.yaml))
        if args.auto_tune:
            settings, report = auto_tune(points, metadata, settings)
            metadata['auto_tuning_report'] = report
        if args.cell_size is not None:
            settings = replace(settings, cell_size=args.cell_size)
            settings.validate()
        geoms = reconstruct(points, metadata, settings)
        export(args.output, geoms, metadata, settings,
               scene_source_reference(source, args.output, args.project))
        if args.update_npz:
            from mujoco_map_editor.floor_support import update_project_support
            count = update_project_support(args.project, geoms, metadata, settings,
                                           allow_inferred=args.include_inferred_floor)
            print(f'NPZ floor support updated: {count:,} points')
        print(f'{len(geoms)} geometries → {args.output}/scene.xml')
        return
    from PyQt5 import QtWidgets
    app = QtWidgets.QApplication(sys.argv[:1])
    window = create_editor(args)
    window.show()
    app.exec_()


def create_editor(args, parent=None):
    """Create a scene editor in the existing Qt application (no second event loop)."""
    from PyQt5 import QtCore, QtWidgets
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy.spatial.transform import Rotation

    class Worker(QtCore.QThread):
        done = QtCore.pyqtSignal(object)
        failed = QtCore.pyqtSignal(str)
        def __init__(self, job):
            """バックグラウンドで実行する処理を保持する。"""
            super().__init__()
            self.job = job
        def run(self):
            """処理を別スレッドで実行し、結果かエラーをGUIへ通知する。"""
            try:
                self.done.emit(self.job())
            except Exception as exc:
                self.failed.emit(str(exc))

    class Editor(QtWidgets.QMainWindow):
        def __init__(self):
            """エディタの入力欄、調整項目、3Dプレビューを構築する。"""
            super().__init__(parent, QtCore.Qt.Window)
            self.setWindowTitle('MuJoCo Map Editor — MuJoCoシーン（任意）' if args.project
                                else '点群 → MuJoCo 環境エディタ')
            self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            if args.project and parent is not None:
                self.setWindowModality(QtCore.Qt.WindowModal)
            self.resize(1400, 900)
            self.points = None
            self.geoms = None
            self.worker = None
            self.axes = None
            self.view_bounds = None
            self.metadata = {}
            self.source = ''
            self.settings = Settings(stair_mode='steps')
            splitter = QtWidgets.QSplitter()
            self.setCentralWidget(splitter)
            panel = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(panel)
            form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(panel)
            splitter.addWidget(scroll)
            if args.project:
                project = Path(args.project).resolve()
                source = args.pcd or project_cloud_path(project)
                self.pcd = self.path_row(form, '生成用PCD', str(source or ''), PCD_FILE_FILTER)
                self.yml = QtWidgets.QLineEdit(str(project / 'semantic_map.yaml'))
                self.yml.setReadOnly(True)
                form.addRow('意味地図', self.yml)
            else:
                self.pcd = self.path_row(form, '点群', args.pcd or '', PCD_FILE_FILTER)
                self.yml = self.path_row(form, 'YAML（任意）', args.yaml or '', 'YAML (*.yaml *.yml)')
            self.load_button = QtWidgets.QPushButton('読み込む / 床候補を抽出')
            self.load_button.clicked.connect(self.load)
            form.addRow(self.load_button)
            self.auto_button = QtWidgets.QPushButton('点群からパラメータを自動調整')
            self.auto_button.setEnabled(False)
            self.auto_button.clicked.connect(self.tune)
            form.addRow(self.auto_button)
            self.tuning_info = QtWidgets.QLabel('セル寸法・床抽出幅・平滑化・格子角度を推定します。')
            self.tuning_info.setWordWrap(True)
            self.tuning_info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            form.addRow(self.tuning_info)
            self.method = QtWidgets.QComboBox()
            self.method.addItem('建物再構成（平面床・連続壁）', 'architectural')
            self.method.addItem('従来のボクセル再構成', 'voxels')
            self.method.currentIndexChanged.connect(self.dirty)
            form.addRow('生成方式', self.method)
            self.stair_generation = QtWidgets.QCheckBox('MJCFに階段形状を生成する')
            self.stair_generation.setChecked(True)
            self.stair_generation.stateChanged.connect(self.dirty)
            form.addRow(self.stair_generation)
            self.landing_generation = QtWidgets.QCheckBox('MJCFに踊り場形状を生成する')
            self.landing_generation.setChecked(True)
            self.landing_generation.stateChanged.connect(self.dirty)
            form.addRow(self.landing_generation)
            self.detection_info = QtWidgets.QLabel(
                'PCDと保存済み意味地図から生成します。NPZは使用しません。'
                '意味地図YAMLは上書きしません。保存時にNPZ床支持点を更新できます。' if args.project else
                '階段・踊り場は自動生成しません。MuJoCo Map Editorで注釈してYAMLへ保存してください。')
            self.detection_info.setWordWrap(True)
            self.detection_info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            form.addRow(self.detection_info)
            self.connection_info = QtWidgets.QLabel('階段端の接続状態は再構築後に表示します。')
            self.connection_info.setWordWrap(True)
            form.addRow(self.connection_info)
            self.controls = {}
            for key, label, low, high, scale in (
                ('cell_size', 'セル寸法 [m]', 5, 200, 100),
                ('stair_snap_grid', '階段の長方形補正格子 [m]（0で無効）', 0, 100, 100),
                ('stair_cut_below', '階段下の床削除深さ [m]', 0, 1000, 100),
                ('landing_clearance', '踊り場上空の床削除高さ [m]', 0, 10000, 1000),
                ('floor_cut_margin', '階段の床開口の余白 [m]', 0, 200, 100),
                ('stair_connection_max', '階段端の接続補修の最大長 [m]', 0, 300, 100),
                ('floor_band', '床の抽出幅 ±[m]', 2, 100, 100),
                ('floor_smoothing', '床の平滑化 / 平面化強度', 0, 100, 10),
                ('floor_closing', '床の隙間補修 [cell]', 0, 5, 1),
                ('floor_hole_area', '補修する床穴の最大面積 [m²]', 0, 200, 10),
                ('minimum_floor_area', '残す床の最小面積 [m²]', 0, 2000, 100),
                ('wall_support_layers', '壁と認める高さ層数', 1, 10, 1),
                ('wall_min_points', '壁の各層の必要点数', 1, 20, 1),
                ('wall_height', '最上階の壁高さ [m]', 50, 1000, 100),
                ('wall_smoothing', '壁の隙間補完 [cell]', 0, 5, 1),
                ('wall_alpha', '壁の不透明度', 0, 100, 100),
                ('yaw_degrees', '壁に合わせる格子角度 [°]', -180, 180, 1),
                ('step_height', '階段の最大段高 [m]', 2, 50, 100),
                ('stair_ramp_friction', '階段スロープの滑り摩擦係数', 10, 1000, 100),
                ('stair_ramp_priority', 'スロープ接触優先度', 0, 10, 1),
                ('thickness', '床・階段の厚さ [m]', 1, 100, 100)):
                row = QtWidgets.QWidget()
                layout = QtWidgets.QHBoxLayout(row)
                layout.setContentsMargins(0, 0, 0, 0)
                slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
                slider.setRange(low, high)
                spin = QtWidgets.QDoubleSpinBox()
                spin.setRange(low/scale, high/scale)
                if key == 'landing_clearance':
                    spin.setDecimals(3)
                spin.setSingleStep(1/scale)
                slider.valueChanged.connect(lambda v, s=spin, c=scale: s.setValue(v/c))
                spin.valueChanged.connect(lambda v, s=slider, c=scale: s.setValue(round(v*c)))
                spin.setValue(getattr(self.settings, key))
                spin.valueChanged.connect(self.dirty)
                layout.addWidget(slider)
                layout.addWidget(spin)
                self.controls[key] = spin
                form.addRow(label, row)
            class ContactDimension(QtWidgets.QComboBox):
                def value(self):
                    return self.currentData()

                def setValue(self, value):
                    self.setCurrentIndex(self.findData(int(value)))

            condim = ContactDimension()
            for dimension in (1, 3, 4, 6):
                condim.addItem(str(dimension), dimension)
            condim.setValue(self.settings.stair_ramp_condim)
            condim.currentIndexChanged.connect(self.dirty)
            self.controls['stair_ramp_condim'] = condim
            form.addRow('スロープ接触次元 (condim)', condim)
            self.mode = QtWidgets.QComboBox()
            for title, mode in zip(('段差で衝突', 'LiDAR:段差 / 接触:スロープ', 'LiDARのみ（衝突なし）', 'スロープ（LiDAR・接触）'), MODES):
                self.mode.addItem(title, mode)
            self.mode.setCurrentIndex(MODES.index(self.settings.stair_mode))
            self.mode.currentIndexChanged.connect(self.dirty)
            form.addRow('階段の標準モード', self.mode)
            form.addRow(QtWidgets.QLabel('床 / 階段の編集 YAML（座標は元の点群と同じ、単位m）'))
            self.annotations = QtWidgets.QPlainTextEdit()
            self.annotations.setMinimumHeight(260)
            self.annotations.textChanged.connect(self.dirty)
            form.addRow(self.annotations)
            form.addRow(QtWidgets.QLabel('階段ごとの寸法（幅・段高・生成モード）'))
            self.stair_table = QtWidgets.QTableWidget(0, 4)
            self.stair_table.setHorizontalHeaderLabels(['階段ID', '幅 [m]', '段高 [m]', 'モード'])
            self.stair_table.horizontalHeader().setStretchLastSection(True)
            self.stair_table.setMinimumHeight(90)
            self.stair_table.setMaximumHeight(230)
            form.addRow(self.stair_table)
            self.update_button = QtWidgets.QPushButton('設定を適用して再構築')
            self.update_button.clicked.connect(self.build)
            form.addRow(self.update_button)
            self.floor_filter = QtWidgets.QComboBox()
            self.floor_filter.addItem('すべての階', -1)
            self.floor_filter.currentIndexChanged.connect(self.draw)
            form.addRow('表示する階層', self.floor_filter)
            self.show_cloud = QtWidgets.QCheckBox('元の点群を重ねる（最大20,000点）')
            self.show_cloud.stateChanged.connect(self.draw)
            form.addRow(self.show_cloud)
            reset_view = QtWidgets.QPushButton('表示を全体に戻す')
            reset_view.clicked.connect(self.reset_view)
            form.addRow(reset_view)
            self.output = QtWidgets.QLineEdit(args.output)
            if args.project:
                self.output.setReadOnly(True)
            form.addRow('出力ディレクトリ', self.output)
            self.update_npz = QtWidgets.QCheckBox('生成した平滑床をNPZ床支持点に反映する')
            self.include_inferred_floor = QtWidgets.QCheckBox('未観測・補完床も含める（要現地確認）')
            has_npz = bool(args.project and (Path(args.project) / 'voxel_map.npz').is_file())
            self.update_npz.setVisible(has_npz)
            self.include_inferred_floor.setVisible(has_npz)
            self.update_npz.setChecked(has_npz)
            inferred = bool(getattr(args, 'include_inferred_floor', False))
            if has_npz and not inferred:
                with np.load(Path(args.project) / 'voxel_map.npz', allow_pickle=False) as stored:
                    inferred = bool(stored['floor_support_allow_inferred']) if 'floor_support_allow_inferred' in stored else False
            self.include_inferred_floor.setChecked(inferred)
            self.update_npz.toggled.connect(self.include_inferred_floor.setEnabled)
            self.include_inferred_floor.setEnabled(has_npz)
            if has_npz:
                form.addRow(self.update_npz)
                form.addRow(self.include_inferred_floor)
            self.save_button = QtWidgets.QPushButton('MJCF / 設定YAMLを書き出す')
            self.save_button.clicked.connect(self.save)
            self.save_button.setEnabled(False)
            form.addRow(self.save_button)
            self.figure = Figure()
            self.canvas = FigureCanvasQTAgg(self.figure)
            self.canvas.mpl_connect('scroll_event', self.zoom)
            self.preview = QtWidgets.QStackedWidget()
            self.preview_message = QtWidgets.QLabel(
                '点群マップを選択してください\n\n'
                '左側で点群と必要ならYAMLを選び、\n'
                '「読み込む / 床候補を抽出」を押すと、ここに3Dプレビューが表示されます。')
            self.preview_message.setAlignment(QtCore.Qt.AlignCenter)
            self.preview_message.setWordWrap(True)
            self.preview_message.setStyleSheet('background: #f4f6f8; color: #334155; padding: 24px; font-size: 16px;')
            self.preview.addWidget(self.preview_message)
            self.preview.addWidget(self.canvas)
            splitter.addWidget(self.preview)
            splitter.setSizes([550, 850])
            self.exit_button = QtWidgets.QPushButton('閉じる' if parent is not None else '終了')
            self.exit_button.clicked.connect(self.close)
            self.statusBar().addPermanentWidget(self.exit_button)
            self.statusBar().showMessage('点群とYAMLを選択してください。3Dビューはドラッグで回転できます。')
            if args.project and not self.pcd.text().strip():
                self.preview_message.setText('意味地図が参照するPCDが見つかりません。\n'
                                             '生成用PCDを選択して「読み込む」を押してください。')
            elif args.project or args.pcd or args.yaml:
                QtCore.QTimer.singleShot(0, self.load)

        def path_row(self, form, title, value, pattern):
            """ファイルパス入力欄と参照ボタンを一行にまとめる。"""
            row = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            edit = QtWidgets.QLineEdit(value)
            button = QtWidgets.QPushButton('選択')
            def choose():
                """ファイル選択ダイアログの結果をパス入力欄へ反映する。"""
                path, _ = QtWidgets.QFileDialog.getOpenFileName(self, title, '', pattern)
                if path:
                    edit.setText(path)
            button.clicked.connect(choose)
            layout.addWidget(edit)
            layout.addWidget(button)
            form.addRow(title, row)
            return edit

        def dirty(self, *unused):
            """設定変更後の古い生成結果を保存できない状態にする。"""
            if hasattr(self, 'save_button'):
                self.save_button.setEnabled(False)
                self.statusBar().showMessage('設定が変更されました。「設定を適用して再構築」を押してください。')

        def run_job(self, job, callback):
            """重い処理をWorkerへ渡し、完了後のGUI更新を登録する。"""
            self.centralWidget().setEnabled(False)
            self.statusBar().showMessage('処理中…')
            self.worker = Worker(job)
            self.worker.done.connect(callback)
            self.worker.failed.connect(self.error)
            self.worker.finished.connect(lambda: self.centralWidget().setEnabled(True))
            self.worker.start()

        def error(self, message):
            """処理エラーをステータス欄とダイアログに表示する。"""
            self.statusBar().showMessage(message)
            if self.preview.currentWidget() == self.preview_message:
                self.preview_message.setText('プレビューを生成できませんでした。\n\n' + message)
            QtWidgets.QMessageBox.warning(self, '処理エラー', message)

        def load(self):
            """入力点群とYAMLを非同期に読み込み、初期シーンを生成する。"""
            pcd, yml = self.pcd.text().strip(), self.yml.text().strip()
            self.preview_message.setText('マップを読み込み、3Dプレビューを生成しています…')
            self.preview.setCurrentWidget(self.preview_message)
            self.save_button.setEnabled(False)
            def load_and_build():
                """入力読込と必要な自動調整を行って初期形状を返す。"""
                inputs = (load_project_inputs(args.project, pcd or None) if args.project
                          else load_inputs(pcd, yml or None))
                points, metadata, settings, _ = inputs
                if args.auto_tune:
                    settings, report = auto_tune(points, metadata, settings)
                    metadata['auto_tuning_report'] = report
                if args.cell_size is not None:
                    settings = replace(settings, cell_size=args.cell_size)
                    settings.validate()
                inputs = points, metadata, settings, inputs[3]
                return inputs, reconstruct(points, metadata, settings)
            self.run_job(load_and_build, self.loaded)

        def loaded(self, result):
            """読み込んだ注釈・設定・階段情報をGUIへ反映する。"""
            inputs, geoms = result
            self.points, self.metadata, self.settings, self.source = inputs
            for key, spin in self.controls.items():
                spin.setValue(getattr(self.settings, key))
            self.mode.setCurrentIndex(MODES.index(self.settings.stair_mode))
            self.method.setCurrentIndex(0 if self.settings.reconstruction_mode == 'architectural' else 1)
            self.set_annotations(self.metadata)
            self.stair_generation.blockSignals(True)
            self.stair_generation.setChecked(bool(self.metadata.get('stair_generation_enabled', True)))
            self.stair_generation.blockSignals(False)
            self.landing_generation.blockSignals(True)
            self.landing_generation.setChecked(bool(self.metadata.get('landing_generation_enabled', False)))
            self.landing_generation.blockSignals(False)
            self.set_stair_controls(self.metadata)
            self.auto_button.setEnabled(True)
            self.tuning_info.setText('点群からパラメータを推定できます。推定後も手動で変更可能です。')
            self.built((geoms, self.metadata, self.settings))

        def set_annotations(self, metadata):
            """編集対象の注釈をYAML欄へ表示する。"""
            fields = ('floors', 'stairs', 'landings', 'reconstruction', 'stair_detection',
                      'stair_generation_enabled', 'landing_generation_enabled')
            self.annotations.blockSignals(True)
            self.annotations.setPlainText(yaml.safe_dump(
                {k: metadata[k] for k in fields if k in metadata},
                sort_keys=False, allow_unicode=True))
            self.annotations.blockSignals(False)

        def set_stair_controls(self, metadata):
            """階段ごとの幅・段高・生成方式を表に並べる。"""
            stairs = metadata.get('stairs', [])
            self.stair_table.setRowCount(0)
            for row, stair in enumerate(stairs):
                self.stair_table.insertRow(row)
                item = QtWidgets.QTableWidgetItem(str(stair.get('id', f'stair_{row+1}')))
                item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                self.stair_table.setItem(row, 0, item)
                width = QtWidgets.QDoubleSpinBox()
                width.setRange(.2, 8.)
                width.setDecimals(2)
                width.setSingleStep(.05)
                width.setValue(float(stair.get('width', 1.2)))
                step = QtWidgets.QDoubleSpinBox()
                step.setRange(.02, .5)
                step.setDecimals(2)
                step.setSingleStep(.01)
                step.setValue(float(stair.get('step_height', stair.get('detection', {}).get('estimated_step_height', self.settings.step_height))))
                mode = QtWidgets.QComboBox()
                for title, value in zip(('標準設定', '段差で衝突', '段差LiDAR / スロープ接触', 'LiDARのみ', '全スロープ'), ('default', *MODES)):
                    mode.addItem(title, value)
                value = stair.get('mode', 'default')
                mode.setCurrentIndex(max(0, mode.findData(value)))
                self.stair_table.setCellWidget(row, 1, width)
                self.stair_table.setCellWidget(row, 2, step)
                self.stair_table.setCellWidget(row, 3, mode)
                width.valueChanged.connect(self.dirty)
                step.valueChanged.connect(self.dirty)
                mode.currentIndexChanged.connect(self.dirty)

        def apply_stair_controls(self, metadata):
            """階段表で変更した値を注釈データへ書き戻す。"""
            rows = {}
            for row in range(self.stair_table.rowCount()):
                item = self.stair_table.item(row, 0)
                if item is None:
                    continue
                rows[item.text()] = (self.stair_table.cellWidget(row, 1).value(),
                                     self.stair_table.cellWidget(row, 2).value(),
                                     self.stair_table.cellWidget(row, 3).currentData())
            for stair in metadata.get('stairs', []):
                if stair.get('id') not in rows:
                    continue
                stair['width'], stair['step_height'], mode = rows[stair['id']]
                if mode == 'default':
                    stair.pop('mode', None)
                else:
                    stair['mode'] = mode
            return metadata

        def build(self):
            """現在の注釈とGUI設定からシーンを再構築する。"""
            try:
                if self.points is None:
                    raise ValueError('点群を読み込んでください')
                annotations = yaml.safe_load(self.annotations.toPlainText())
                if not isinstance(annotations, dict) or 'floors' not in annotations:
                    raise ValueError('floors / stairsのYAMLを入力してください')
                metadata = dict(self.metadata, **annotations)
                metadata['stair_generation_enabled'] = self.stair_generation.isChecked()
                metadata['landing_generation_enabled'] = self.landing_generation.isChecked()
                metadata = self.apply_stair_controls(metadata)
                settings = Settings(**{k: spin.value() for k, spin in self.controls.items()}, stair_mode=self.mode.currentData(), reconstruction_mode=self.method.currentData())
                points = self.points
                self.run_job(lambda: (reconstruct(points, metadata, settings), metadata, settings), self.built)
            except Exception as exc:
                self.error(str(exc))

        def tune(self):
            """現在の点群から推奨パラメータを推定して再構築する。"""
            try:
                if self.points is None:
                    raise ValueError('点群を読み込んでください')
                annotations = yaml.safe_load(self.annotations.toPlainText())
                if not isinstance(annotations, dict) or 'floors' not in annotations:
                    raise ValueError('floors / stairsのYAMLを入力してください')
                metadata = self.apply_stair_controls(dict(self.metadata, **annotations))
                metadata['stair_generation_enabled'] = self.stair_generation.isChecked()
                metadata['landing_generation_enabled'] = self.landing_generation.isChecked()
                current = Settings(**{k: spin.value() for k, spin in self.controls.items()}, stair_mode=self.mode.currentData(), reconstruction_mode=self.method.currentData())
                points = self.points
                def job():
                    """自動調整結果を使ってバックグラウンドで形状を作り直す。"""
                    tuned, report = auto_tune(points, metadata, current)
                    metadata['auto_tuning_report'] = report
                    return reconstruct(points, metadata, tuned), metadata, tuned
                self.run_job(job, self.tuned)
                self.statusBar().showMessage('点群密度・床ノイズ・壁方向を解析し、プレビューを再構築しています…')
            except Exception as exc:
                self.error(str(exc))

        def tuned(self, result):
            """推定した設定と診断結果をGUIに表示する。"""
            for key, spin in self.controls.items():
                spin.setValue(getattr(result[2], key))
            report = result[1]['auto_tuning_report']
            noise = report['floor_noise_m']
            self.tuning_info.setText(
                f"推定点間隔: {report['spacing_m']:.3f} m / "
                + (f'床ノイズ: {noise:.3f} m' if noise is not None else '床ノイズ: 推定不可')
                + f" / 壁方向確信度: {report['wall_direction_confidence']:.0%}"
                + '\n' + '\n'.join(report['notes'])
                + '\n推定値を適用しました。開口部や階段周辺を確認してください。')
            self.built(result)

        def zoom(self, event):
            """3Dプレビュー上のホイール操作で表示範囲を拡大縮小する。"""
            if self.axes is None or event.inaxes is not self.axes or self.view_bounds is None:
                return
            zoom_axes(self.axes, event.step, np.diff(self.view_bounds, axis=1).ravel())
            self.canvas.draw_idle()

        def reset_view(self):
            """3Dプレビューの視点と表示範囲を初期状態へ戻す。"""
            if self.axes is None or self.view_bounds is None:
                return
            for setter, bounds in zip((self.axes.set_xlim3d, self.axes.set_ylim3d, self.axes.set_zlim3d), self.view_bounds):
                setter(*bounds)
            self.axes.view_init(elev=30, azim=-60)
            self.canvas.draw_idle()

        def built(self, result):
            """生成済み形状を保持し、接続状況と階層選択を更新する。"""
            self.geoms, self.metadata, self.settings = result
            connections = self.metadata.get('reconstruction_report', {}).get('connections', [])
            failed = [f"{c['stair']}:{c['end']} ({c['status']})" for c in connections
                      if c['status'] != 'connected']
            if connections:
                self.connection_info.setText(
                    f'階段端の接続: {len(connections)-len(failed)}/{len(connections)} 箇所' +
                    (' / 未接続: ' + ', '.join(failed) if failed else ' / 全端点を床へ接続しました'))
            else:
                self.connection_info.setText('接続補修は建物再構成で階段形状を出力するときに行います。')
            self.set_annotations(self.metadata)
            self.set_stair_controls(self.metadata)
            self.floor_filter.blockSignals(True)
            self.floor_filter.clear()
            self.floor_filter.addItem('すべての階', -1)
            for i, floor in enumerate(sorted(self.metadata['floors'], key=lambda f: f['elevation'])):
                self.floor_filter.addItem(str(floor['id']), i)
            self.floor_filter.blockSignals(False)
            self.save_button.setEnabled(True)
            self.draw()

        def draw(self, *unused):
            """選択中の階層の形状と任意の元点群を3D表示する。"""
            if not self.geoms:
                return
            self.preview.setCurrentWidget(self.canvas)
            self.figure.clear()
            ax = self.figure.add_subplot(111, projection='3d')
            self.axes = ax
            floor = self.floor_filter.currentData()
            selected = [g for g in self.geoms if floor == -1 or g['floor'] == floor]
            shown = selected[::max(1, int(np.ceil(len(selected)/6000)))]
            faces, colors, all_vertices = [], [], []
            corners = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1], [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]])
            for g in shown:
                vertices = Rotation.from_euler('xyz', g['euler']).apply(np.asarray(g['vertices']) if 'vertices' in g else corners*np.array(g['size'])) + g['pos']
                all_vertices.extend(vertices)
                for ids in ((0,1,2,3), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7)):
                    faces.append(vertices[list(ids)])
                    colors.append(g['rgba'])
            ax.add_collection3d(Poly3DCollection(faces, facecolors=colors, linewidths=.05, edgecolors=(0,0,0,.08)))
            if self.show_cloud.isChecked():
                cloud = self.points[::max(1, int(np.ceil(len(self.points)/20000)))]
                if floor != -1:
                    levels = sorted(float(f['elevation']) for f in self.metadata['floors'])
                    cloud = cloud[(cloud[:,2] >= levels[floor]-self.settings.floor_band) & (cloud[:,2] < (levels[floor+1] if floor+1 < len(levels) else np.inf))]
                ax.scatter(*cloud.T, s=.3, c='black', alpha=.3)
            if all_vertices:
                vertices = np.array(all_vertices)
                low, high = vertices.min(axis=0), vertices.max(axis=0)
                for setter, lo, hi in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), low, high):
                    setter(lo-.1, hi+.1)
                ax.set_box_aspect(np.maximum(high-low, .1))
            self.view_bounds = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
            ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
            self.canvas.draw_idle()
            self.statusBar().showMessage(f'全{len(self.geoms):,}形状 / 表示{len(shown):,}形状（多い場合はプレビューのみ間引き）')

        def save(self):
            """現在の生成形状と編集情報を指定ディレクトリへ保存する。"""
            try:
                source = scene_source_reference(self.source, self.output.text(), args.project)
                export(self.output.text(), self.geoms, self.metadata, self.settings, source)
                message = f'保存しました: {self.output.text()}'
                if self.update_npz.isChecked():
                    from mujoco_map_editor.floor_support import update_project_support
                    try:
                        count = update_project_support(args.project, self.geoms, self.metadata,
                                                       self.settings, allow_inferred=self.include_inferred_floor.isChecked())
                    except Exception as exc:
                        self.error(message + '\nNPZは更新していません: ' + str(exc))
                        return
                    message += f' / NPZ床支持点更新: {count:,}点'
                    if parent is not None and hasattr(parent, 'scene_support_updated'):
                        parent.scene_support_updated(args.project)
                self.statusBar().showMessage(message)
            except Exception as exc:
                self.error(str(exc))

        def closeEvent(self, event):
            """バックグラウンド処理中の終了を保留する。"""
            if self.worker is not None and self.worker.isRunning():
                self.statusBar().showMessage('処理の完了後に閉じてください')
                event.ignore()
                return
            answer = QtWidgets.QMessageBox.question(
                self, '終了確認', '未保存の変更は失われます。MuJoCoエディタを閉じますか？',
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No)
            if answer == QtWidgets.QMessageBox.Yes:
                event.accept()
            else:
                event.ignore()

    return Editor()

if __name__ == '__main__':
    main()
