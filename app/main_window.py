"""Main desktop window."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from PyQt5.QtCore import Qt

from app.styles import APP_STYLE
from app.widgets import ImagePreview
from core.detector import DetectionConfig, ShapeDetector
from core.image_io import ImageIOError, read_image, write_image


class DetectionThread(QThread):
    """Run CPU-bound detection without blocking window repainting."""

    succeeded = pyqtSignal(object, object, object)
    failed = pyqtSignal(str)

    def __init__(self, image: np.ndarray, config: DetectionConfig) -> None:
        super().__init__()
        self._image = image.copy()
        self._config = config

    def run(self) -> None:
        try:
            result, shapes, debug = ShapeDetector(self._config).detect_with_debug(
                self._image
            )
            self.succeeded.emit(result, shapes, debug)
        except Exception as exc:  # GUI boundary: turn all failures into a user message
            self.failed.emit(str(exc))


def recommended_fusion_settings() -> dict[str, Any]:
    """Return a fresh copy of recommended fusion/debug parameters."""
    return {
        "max_area_ratio": 0.70,
        "min_line_length_ratio": 0.04,
        "angle_cluster_tolerance": 12.0,
        "min_edge_support": 0.20,
        "acceptance_threshold": 0.52,
        "polygon_iou_threshold": 0.45,
        "collinear_distance_tolerance": 15.0,
        "show_support_lines": False,
        "show_vanishing_points": False,
        "show_candidate_quads": False,
        "show_rejected_candidates": False,
        "show_intermediate_images": False,
    }


class FusionSettingsDialog(QDialog):
    """Compact advanced settings dialog for the fusion detector."""

    def __init__(self, settings: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("融合检测高级参数")
        self.setMinimumWidth(460)
        self._inputs: dict[str, Any] = {}
        root = QVBoxLayout(self)
        form = QFormLayout()
        root.addLayout(form)
        specifications = [
            ("max_area_ratio", "最大面积占比", 0.05, 0.95, 0.01, 100.0, " %"),
            ("min_line_length_ratio", "最小线段长度比例", 0.01, 0.20, 0.01, 100.0, " %"),
            ("angle_cluster_tolerance", "方向聚类容差", 3.0, 30.0, 1.0, 1.0, "°"),
            ("min_edge_support", "边缘支撑率阈值", 0.05, 0.80, 0.05, 1.0, ""),
            ("acceptance_threshold", "综合评分阈值", 0.20, 0.90, 0.01, 1.0, ""),
            ("polygon_iou_threshold", "多边形 IoU 阈值", 0.10, 0.90, 0.05, 1.0, ""),
            ("collinear_distance_tolerance", "共线距离容差", 4.0, 40.0, 1.0, 1.0, ""),
        ]
        for key, label, minimum, maximum, step, scale, suffix in specifications:
            spin = QDoubleSpinBox()
            spin.setRange(minimum * scale, maximum * scale)
            spin.setSingleStep(step * scale)
            spin.setDecimals(2 if scale == 1.0 else 1)
            spin.setSuffix(suffix)
            spin.setValue(float(settings[key]) * scale)
            self._inputs[key] = (spin, scale)
            form.addRow(label, spin)
        checks = [
            ("show_support_lines", "显示支持直线"),
            ("show_vanishing_points", "显示消失点"),
            ("show_candidate_quads", "显示候选四边形"),
            ("show_rejected_candidates", "显示被淘汰候选"),
            ("show_intermediate_images", "显示中间处理图"),
        ]
        for key, label in checks:
            checkbox = QCheckBox(label)
            checkbox.setChecked(bool(settings[key]))
            self._inputs[key] = checkbox
            form.addRow("", checkbox)
        controls = QHBoxLayout()
        restore = QPushButton("恢复推荐参数")
        restore.clicked.connect(self._restore)
        controls.addWidget(restore)
        controls.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        controls.addWidget(buttons)
        root.addLayout(controls)

    def _restore(self) -> None:
        defaults = recommended_fusion_settings()
        for key, control in self._inputs.items():
            if isinstance(control, tuple):
                widget, scale = control
                widget.setValue(float(defaults[key]) * scale)
            else:
                control.setChecked(bool(defaults[key]))

    def values(self) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, control in self._inputs.items():
            if isinstance(control, tuple):
                widget, scale = control
                output[key] = widget.value() / scale
            else:
                output[key] = control.isChecked()
        return output


class MainWindow(QMainWindow):
    """Competition-friendly single-image shape detection interface."""

    def __init__(self) -> None:
        super().__init__()
        self._image_path: Path | None = None
        self._original: np.ndarray | None = None
        self._result: np.ndarray | None = None
        self._worker: DetectionThread | None = None
        self._debug_images: dict[str, np.ndarray] = {}
        self._fusion_settings = recommended_fusion_settings()
        self._build_ui()

    def _build_ui(self) -> None:
        self.setWindowTitle("几何图形智能识别与顶点标注系统")
        self.resize(1400, 850)
        self.setMinimumSize(1050, 680)
        self.setStyleSheet(APP_STYLE)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 14, 18, 10)
        root.setSpacing(12)
        self.header_frame = self._make_header()
        root.addWidget(self.header_frame)
        root.addLayout(self._make_toolbar())

        self.image_splitter = QSplitter(Qt.Horizontal)
        self.image_splitter.addWidget(self._make_image_panel("原始图片", True))
        self.image_splitter.addWidget(self._make_image_panel("识别结果", False))
        self.image_splitter.setSizes([700, 700])
        self.image_splitter.setChildrenCollapsible(False)
        root.addWidget(self.image_splitter, 1)

        self.lower_tabs = QTabWidget()
        self.lower_tabs.setDocumentMode(True)
        self.lower_tabs.addTab(self._make_parameters(), "检测参数")
        self.lower_tabs.addTab(self._make_result_table(), "识别结果")
        self.lower_tabs.addTab(self._make_candidate_table(), "候选调试")
        self.lower_tabs.setTabVisible(2, False)
        self.lower_tabs.setMinimumHeight(190)
        self.lower_tabs.setMaximumHeight(230)
        root.addWidget(self.lower_tabs, 0)

        self.setCentralWidget(central)
        self.statusBar().showMessage("就绪 · 请上传一张图片")

    def _make_header(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("header")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 10, 16, 10)
        title = QLabel("几何图形智能识别与顶点标注系统")
        title.setObjectName("title")
        subtitle = QLabel("Geometric Shape Detection and Vertex Annotation System")
        subtitle.setObjectName("subtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        return frame

    def _make_toolbar(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        self.upload_button = QPushButton("上传图片")
        self.detect_button = QPushButton("开始识别")
        self.detect_button.setObjectName("primaryButton")
        self.save_button = QPushButton("保存结果")
        self.reset_button = QPushButton("重置")
        self.focus_button = QPushButton("专注预览")
        self.advanced_button = QPushButton("高级参数")
        self.restore_parameters_button = QPushButton("恢复推荐参数")
        self.detect_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.upload_button.clicked.connect(self._upload_image)
        self.detect_button.clicked.connect(self._start_detection)
        self.save_button.clicked.connect(self._save_result)
        self.reset_button.clicked.connect(self._reset)
        self.focus_button.clicked.connect(self._toggle_focus_preview)
        self.advanced_button.clicked.connect(self._show_advanced_settings)
        self.restore_parameters_button.clicked.connect(self._restore_recommended_parameters)
        for button in (
            self.upload_button,
            self.detect_button,
            self.save_button,
            self.reset_button,
            self.focus_button,
            self.advanced_button,
            self.restore_parameters_button,
        ):
            layout.addWidget(button)
        layout.addStretch(1)
        return layout

    def _make_image_panel(self, title: str, original: bool) -> QGroupBox:
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        if not original:
            stage_row = QHBoxLayout()
            self.debug_stage_label = QLabel("调试视图")
            self.debug_stage_combo = QComboBox()
            self.debug_stage_combo.currentTextChanged.connect(
                self._debug_stage_changed
            )
            self.debug_stage_label.setVisible(False)
            self.debug_stage_combo.setVisible(False)
            stage_row.addWidget(self.debug_stage_label)
            stage_row.addWidget(self.debug_stage_combo, 1)
            layout.addLayout(stage_row)
        preview = ImagePreview("点击“上传图片”选择本地图片" if original else "识别结果将在这里显示")
        layout.addWidget(preview)
        if original:
            self.original_preview = preview
        else:
            self.result_preview = preview
        return group

    def _make_parameters(self) -> QGroupBox:
        group = QGroupBox("检测参数")
        layout = QGridLayout(group)

        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItem("通用几何图形", "general")
        self.algorithm_combo.addItem("传统包装盒", "package")
        self.algorithm_combo.addItem("轮廓 + 消失点融合（默认）", "fusion")
        self.algorithm_combo.addItem("调试模式", "debug")
        self.algorithm_combo.setCurrentIndex(2)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("自动", "auto")
        self.mode_combo.addItem("边缘检测", "edge")
        self.mode_combo.addItem("二值化", "binary")

        self.area_spin = QDoubleSpinBox()
        self.area_spin.setRange(0.10, 30.0)
        self.area_spin.setValue(0.50)
        self.area_spin.setSingleStep(0.10)
        self.area_spin.setSuffix(" %")
        self.area_spin.setDecimals(2)

        self.rectangularity_spin = QDoubleSpinBox()
        self.rectangularity_spin.setRange(0.30, 0.99)
        self.rectangularity_spin.setValue(0.65)
        self.rectangularity_spin.setSingleStep(0.01)
        self.rectangularity_spin.setDecimals(2)

        self.solidity_spin = QDoubleSpinBox()
        self.solidity_spin.setRange(0.50, 0.99)
        self.solidity_spin.setValue(0.85)
        self.solidity_spin.setSingleStep(0.01)
        self.solidity_spin.setDecimals(2)

        self.max_targets_spin = QSpinBox()
        self.max_targets_spin.setRange(1, 5)
        self.max_targets_spin.setValue(5)

        self.epsilon_spin = QDoubleSpinBox()
        self.epsilon_spin.setRange(0.5, 8.0)
        self.epsilon_spin.setValue(2.0)
        self.epsilon_spin.setSingleStep(0.1)
        self.epsilon_spin.setSuffix(" %")

        self.circularity_spin = QDoubleSpinBox()
        self.circularity_spin.setRange(0.50, 0.99)
        self.circularity_spin.setValue(0.82)
        self.circularity_spin.setSingleStep(0.01)
        self.circularity_spin.setDecimals(2)

        parameter_cells = [
            ("识别算法", self.algorithm_combo),
            ("通用预处理", self.mode_combo),
            ("最小面积占比", self.area_spin),
            ("最小矩形度", self.rectangularity_spin),
            ("最小实心度", self.solidity_spin),
            ("最大目标数量", self.max_targets_spin),
            ("顶点拟合精度", self.epsilon_spin),
            ("通用圆度阈值", self.circularity_spin),
        ]
        for index, (label, widget) in enumerate(parameter_cells):
            row, column_group = divmod(index, 3)
            column = column_group * 2
            layout.addWidget(QLabel(label), row, column)
            layout.addWidget(widget, row, column + 1)

        self.contour_check = QCheckBox("显示原始轮廓")
        self.center_check = QCheckBox("显示中心点")
        self.vertex_check = QCheckBox("显示顶点编号")
        self.name_check = QCheckBox("显示图形名称")
        self.contour_check.setChecked(False)
        for checkbox in (self.center_check, self.vertex_check, self.name_check):
            checkbox.setChecked(True)
        layout.addWidget(self.contour_check, 3, 0)
        layout.addWidget(self.center_check, 3, 1)
        layout.addWidget(self.vertex_check, 3, 2)
        layout.addWidget(self.name_check, 3, 3)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)
        layout.setColumnStretch(5, 1)
        return group

    def _show_advanced_settings(self) -> None:
        dialog = FusionSettingsDialog(self._fusion_settings, self)
        if dialog.exec_() == QDialog.Accepted:
            self._fusion_settings = dialog.values()
            self.statusBar().showMessage("融合检测高级参数已更新")

    def _restore_recommended_parameters(self) -> None:
        self.algorithm_combo.setCurrentIndex(
            self.algorithm_combo.findData("fusion")
        )
        self.mode_combo.setCurrentIndex(self.mode_combo.findData("auto"))
        self.area_spin.setValue(0.50)
        self.rectangularity_spin.setValue(0.65)
        self.solidity_spin.setValue(0.85)
        self.max_targets_spin.setValue(5)
        self.epsilon_spin.setValue(2.0)
        self.circularity_spin.setValue(0.82)
        self.contour_check.setChecked(False)
        self.center_check.setChecked(True)
        self.vertex_check.setChecked(True)
        self.name_check.setChecked(True)
        self._fusion_settings = recommended_fusion_settings()
        self.statusBar().showMessage("已恢复轮廓 + 消失点融合推荐参数")

    def _toggle_focus_preview(self) -> None:
        """Hide or restore secondary panels to maximize image previews."""
        focused = self.lower_tabs.isVisible()
        self.lower_tabs.setVisible(not focused)
        self.header_frame.setVisible(not focused)
        self.focus_button.setText("显示参数与结果" if focused else "专注预览")

    def _make_result_table(self) -> QGroupBox:
        group = QGroupBox("识别结果")
        layout = QVBoxLayout(group)
        self.table = QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels(
            [
                "编号",
                "目标类型",
                "角点数",
                "面积",
                "中心坐标",
                "矩形度",
                "实心度",
                "长宽比",
                "评分",
                "角点来源",
            ]
        )
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        layout.addWidget(self.table)
        return group

    def _make_candidate_table(self) -> QGroupBox:
        group = QGroupBox("候选评分与淘汰原因")
        layout = QVBoxLayout(group)
        self.candidate_table = QTableWidget(0, 12)
        self.candidate_table.setHorizontalHeaderLabels(
            [
                "候选",
                "来源",
                "面积占比",
                "实心度",
                "矩形度",
                "边缘支撑",
                "直线结构",
                "消失点",
                "角度",
                "最终评分",
                "保留",
                "淘汰原因",
            ]
        )
        self.candidate_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.candidate_table.setAlternatingRowColors(True)
        self.candidate_table.verticalHeader().setVisible(False)
        header = self.candidate_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(11, QHeaderView.Stretch)
        layout.addWidget(self.candidate_table)
        return group

    def _upload_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            str(self._image_path.parent if self._image_path else Path.cwd()),
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if not path:
            return
        try:
            image = read_image(path)
        except ImageIOError as exc:
            QMessageBox.warning(self, "无法打开图片", str(exc))
            self.statusBar().showMessage(f"错误 · {exc}")
            return
        self._image_path = Path(path)
        self._original = image
        self._result = None
        self._debug_images = {}
        self.original_preview.set_image(image)
        self.result_preview.clear_image()
        self.table.setRowCount(0)
        self.candidate_table.setRowCount(0)
        self.lower_tabs.setTabVisible(2, False)
        self.debug_stage_combo.clear()
        self.debug_stage_combo.setVisible(False)
        self.debug_stage_label.setVisible(False)
        self.detect_button.setEnabled(True)
        self.save_button.setEnabled(False)
        height, width = image.shape[:2]
        self.statusBar().showMessage(
            f"已加载 · {self._image_path.name} · {width} × {height} · 等待识别"
        )

    def _current_config(self) -> DetectionConfig:
        advanced = self._fusion_settings
        algorithm_mode = str(self.algorithm_combo.currentData())
        return DetectionConfig(
            algorithm_mode=algorithm_mode,
            mode=str(self.mode_combo.currentData()),
            min_area_ratio=self.area_spin.value() / 100.0,
            max_area_ratio=float(advanced["max_area_ratio"]),
            min_rectangularity=self.rectangularity_spin.value(),
            min_solidity=self.solidity_spin.value(),
            max_targets=self.max_targets_spin.value(),
            package_iou_threshold=float(advanced["polygon_iou_threshold"]),
            epsilon_ratio=self.epsilon_spin.value() / 100.0,
            circularity_threshold=self.circularity_spin.value(),
            min_line_length_ratio=float(advanced["min_line_length_ratio"]),
            angle_cluster_tolerance=float(
                advanced["angle_cluster_tolerance"]
            ),
            min_edge_support=float(advanced["min_edge_support"]),
            acceptance_threshold=float(advanced["acceptance_threshold"]),
            polygon_iou_threshold=float(advanced["polygon_iou_threshold"]),
            collinear_distance_tolerance=float(
                advanced["collinear_distance_tolerance"]
            ),
            show_support_lines=bool(advanced["show_support_lines"]),
            show_vanishing_points=bool(advanced["show_vanishing_points"]),
            show_candidate_quads=bool(advanced["show_candidate_quads"]),
            show_rejected_candidates=bool(
                advanced["show_rejected_candidates"]
            ),
            show_intermediate_images=bool(
                advanced["show_intermediate_images"]
                or algorithm_mode == "debug"
            ),
            show_contours=self.contour_check.isChecked(),
            show_centers=self.center_check.isChecked(),
            show_vertex_labels=self.vertex_check.isChecked(),
            show_shape_names=self.name_check.isChecked(),
        )

    def _start_detection(self) -> None:
        if self._original is None:
            QMessageBox.information(self, "提示", "请先上传一张图片。")
            return
        self.detect_button.setEnabled(False)
        self.upload_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.statusBar().showMessage("正在识别 · 请稍候…")
        self._worker = DetectionThread(self._original, self._current_config())
        self._worker.succeeded.connect(self._detection_succeeded)
        self._worker.failed.connect(self._detection_failed)
        self._worker.finished.connect(self._detection_finished)
        self._worker.start()

    def _detection_succeeded(
        self,
        result: np.ndarray,
        shapes: list[dict[str, Any]],
        debug: dict[str, Any],
    ) -> None:
        self._result = result
        self._debug_images = debug.get("images", {})
        self.result_preview.set_image(result)
        self._populate_table(shapes)
        self._populate_candidate_table(debug.get("candidates", []))
        self._update_debug_stage_selector()
        has_debug_candidates = bool(debug.get("candidates")) and bool(
            self._debug_images
        )
        self.lower_tabs.setTabVisible(2, has_debug_candidates)
        self.lower_tabs.setCurrentIndex(1)
        self.save_button.setEnabled(True)
        if shapes:
            stats = debug.get("stats", {})
            extra = (
                f" · 轮廓候选 {stats.get('contour_candidate_count', 0)}"
                f" · 直线候选 {stats.get('line_candidate_count', 0)}"
                if stats
                else ""
            )
            self.statusBar().showMessage(
                f"识别完成 · 共检测到 {len(shapes)} 个目标{extra}"
            )
        else:
            stats = debug.get("stats", {})
            message = (
                f"轮廓候选数量：{stats.get('contour_candidate_count', 0)}\n"
                f"直线候选数量：{stats.get('line_candidate_count', 0)}\n"
                f"融合候选数量：{stats.get('fusion_candidate_count', 0)}\n"
                f"最高评分：{stats.get('highest_score', 0.0):.3f}\n"
                f"当前阈值：{stats.get('acceptance_threshold', 0.0):.3f}"
            )
            self.statusBar().showMessage("识别完成 · 未检测到通过评分的目标")
            QMessageBox.information(
                self, "未检测到目标", message
            )

    def _detection_failed(self, message: str) -> None:
        self.statusBar().showMessage(f"识别失败 · {message}")
        QMessageBox.critical(self, "识别失败", message)

    def _detection_finished(self) -> None:
        self.detect_button.setEnabled(self._original is not None)
        self.upload_button.setEnabled(True)
        self._worker = None

    def _populate_table(self, shapes: list[dict[str, Any]]) -> None:
        self.table.setRowCount(len(shapes))
        for row, shape in enumerate(shapes):
            center = shape["center"]
            values = [
                str(shape["id"]),
                shape["shape_name"],
                str(shape["vertex_count"]),
                f"{shape['area']:.1f}",
                f"({center['x']}, {center['y']})",
                f"{shape['rectangularity']:.3f}"
                if shape["shape_type"] in {"package", "fusion_package"}
                else "—",
                f"{shape['solidity']:.3f}"
                if shape["shape_type"] in {"package", "fusion_package"}
                else "—",
                f"{shape['aspect_ratio']:.2f}"
                if shape["shape_type"] in {"package", "fusion_package"}
                else "—",
                f"{shape['score']:.3f}"
                if shape["shape_type"] in {"package", "fusion_package"}
                else "—",
                shape["corner_source"]
                if shape["shape_type"] in {"package", "fusion_package"}
                else "—",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column != 1:
                    item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, column, item)

    def _populate_candidate_table(
        self, candidates: list[dict[str, Any]]
    ) -> None:
        limit = min(len(candidates), 50)
        self.candidate_table.setRowCount(limit)
        for row, candidate in enumerate(candidates[:limit]):
            values = [
                str(candidate["candidate_id"]),
                candidate["source"],
                f"{candidate['area_ratio']:.4f}",
                f"{candidate['solidity']:.3f}",
                f"{candidate['rectangularity']:.3f}",
                f"{candidate['edge_support']:.3f}",
                f"{candidate['line_structure']:.3f}",
                f"{candidate['vanishing_score']:.3f}",
                f"{candidate['angle_score']:.3f}",
                f"{candidate['final_score']:.3f}",
                "是" if candidate["accepted"] else "否",
                candidate["reject_reason"] or "—",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column not in {1, 11}:
                    item.setTextAlignment(Qt.AlignCenter)
                self.candidate_table.setItem(row, column, item)

    def _update_debug_stage_selector(self) -> None:
        self.debug_stage_combo.blockSignals(True)
        self.debug_stage_combo.clear()
        for stage_name in self._debug_images:
            self.debug_stage_combo.addItem(stage_name)
        if "最终结果" in self._debug_images:
            self.debug_stage_combo.setCurrentText("最终结果")
        self.debug_stage_combo.blockSignals(False)
        visible = len(self._debug_images) > 1
        self.debug_stage_combo.setVisible(visible)
        self.debug_stage_label.setVisible(visible)

    def _debug_stage_changed(self, stage_name: str) -> None:
        image = self._debug_images.get(stage_name)
        if image is not None:
            self.result_preview.set_image(image)

    def _save_result(self) -> None:
        if self._result is None:
            QMessageBox.information(self, "提示", "请先完成一次识别。")
            return
        stem = self._image_path.stem if self._image_path else "image"
        directory = self._image_path.parent if self._image_path else Path.cwd()
        default_path = directory / f"{stem}_result.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "保存识别结果", str(default_path), "PNG 图片 (*.png);;JPEG 图片 (*.jpg)"
        )
        if not path:
            return
        if not Path(path).suffix:
            path += ".png"
        try:
            write_image(path, self._result)
        except ImageIOError as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            self.statusBar().showMessage(f"保存失败 · {exc}")
            return
        self.statusBar().showMessage(f"保存成功 · {path}")
        QMessageBox.information(self, "保存成功", f"识别结果已保存到：\n{path}")

    def _reset(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self._image_path = None
        self._original = None
        self._result = None
        self._debug_images = {}
        self.original_preview.clear_image()
        self.result_preview.clear_image()
        self.table.setRowCount(0)
        self.candidate_table.setRowCount(0)
        self.lower_tabs.setTabVisible(2, False)
        self.debug_stage_combo.clear()
        self.debug_stage_combo.setVisible(False)
        self.debug_stage_label.setVisible(False)
        self.detect_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.statusBar().showMessage("已重置 · 请上传一张图片")
