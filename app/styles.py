"""Application stylesheet."""

APP_STYLE = """
QMainWindow, QWidget {
    background: #111827;
    color: #e5e7eb;
    font-family: "Microsoft YaHei UI", "Segoe UI";
    font-size: 13px;
}
QFrame#header {
    background: #172033;
    border-bottom: 1px solid #2c3b55;
}
QLabel#title {
    font-size: 24px;
    font-weight: 700;
    color: #f8fafc;
}
QLabel#subtitle { color: #8fa4c5; }
QPushButton {
    min-height: 36px;
    padding: 0 18px;
    border: 1px solid #405477;
    border-radius: 6px;
    background: #25344d;
    font-weight: 600;
}
QPushButton:hover { background: #304564; border-color: #58c7e8; }
QPushButton:pressed { background: #1d2a40; }
QPushButton:disabled { color: #65738a; background: #1b2638; border-color: #2b394e; }
QPushButton#primaryButton { background: #087ea4; border-color: #22b5d8; }
QPushButton#primaryButton:hover { background: #0a92bc; }
QGroupBox {
    border: 1px solid #2c3b55;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 12px;
    font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #9bdcf0; }
QTabWidget::pane {
    border: 1px solid #2c3b55;
    border-radius: 7px;
    background: #111827;
    top: -1px;
}
QTabBar::tab {
    min-width: 105px;
    min-height: 30px;
    padding: 0 14px;
    background: #172033;
    color: #8fa4c5;
    border: 1px solid #2c3b55;
    border-bottom: 0;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}
QTabBar::tab:selected {
    background: #25344d;
    color: #e8f7fb;
    border-color: #4c7b9a;
}
QLabel#imagePreview {
    background: #0a101c;
    border: 1px dashed #405477;
    border-radius: 8px;
    color: #6e809c;
}
QComboBox, QDoubleSpinBox {
    min-height: 30px;
    background: #172033;
    border: 1px solid #405477;
    border-radius: 5px;
    padding: 0 8px;
}
QCheckBox { spacing: 7px; }
QTableWidget {
    background: #0d1524;
    alternate-background-color: #131f32;
    border: 1px solid #2c3b55;
    gridline-color: #24334a;
    selection-background-color: #155e75;
}
QHeaderView::section {
    background: #1b2940;
    color: #b9c8dc;
    padding: 7px;
    border: 0;
    border-right: 1px solid #2c3b55;
}
QStatusBar { background: #0b1220; color: #91a5c2; }
QSplitter::handle { background: #25344d; width: 3px; height: 3px; }
"""
