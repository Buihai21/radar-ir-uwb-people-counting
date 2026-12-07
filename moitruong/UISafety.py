# -*- coding: utf-8 -*-
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg


class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1507, 640)
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        self.tabWidget = QtWidgets.QTabWidget(self.centralwidget)
        self.tabWidget.setGeometry(QtCore.QRect(0, 0, 1507, 640))
        font = QtGui.QFont()
        font.setFamily("System")
        font.setPointSize(16)
        self.tabWidget.setFont(font)
        self.tabWidget.setStyleSheet(
            "background-color: qradialgradient(spread:reflect, cx:0.5, cy:0.522727, radius:0.5, fx:0.507, fy:0.516636, stop:0.244318 rgba(255, 255, 255, 255), stop:0.715909 rgba(255, 255, 255, 255), stop:0.960227 rgba(230, 255, 253, 255));")
        self.tabWidget.setObjectName("tabWidget")
        self.tab2 = QtWidgets.QWidget()
        self.tab2.setObjectName("tab2")

        self.styles = {'color': 'k', 'font-size': '20px'}
        self.graph = pg.PlotWidget(self.tab2)
        self.graph.setGeometry(QtCore.QRect(320, 30, 1150, 555))
        self.graph.setBackground('w')
        self.graph.showGrid(x=True, y=True)
        self.graph.setLabel("bottom", "Fast-time (Range Bins)", **self.styles)
        self.graph.setLabel("left", "Amplitude (V)", **self.styles)
        self.graph.getAxis("bottom").setTickFont(font)
        self.graph.getAxis("left").setTickFont(font)
        self.graph.setTitle('<span style="color: blue; font-size: 14pt">Novelda X4 Radar Signal</span>')
        self.graph.setStyleSheet("border : 1px solid #1976D2")
        self.graph.setFont(font)
        self.graph.setObjectName("graph")

        self.groupBox = QtWidgets.QGroupBox(self.tab2)
        self.groupBox.setGeometry(QtCore.QRect(30, 345, 261, 240))
        self.groupBox.setFont(font)
        self.groupBox.setStyleSheet(
            "background-color: qradialgradient(spread:reflect, cx:0.5, cy:0.522727, radius:0.5, fx:0.507, fy:0.516636, stop:0.244318 rgba(255, 255, 255, 255), stop:0.715909 rgba(255, 255, 255, 255), stop:0.960227 rgba(184, 254, 255, 255));")
        self.groupBox.setObjectName("groupBox")

        self.lineEdit_threshold = QtWidgets.QLineEdit(self.groupBox)
        self.lineEdit_threshold.setGeometry(QtCore.QRect(55, 80, 150, 31))
        self.lineEdit_threshold.setFont(font)
        self.lineEdit_threshold.setAlignment(QtCore.Qt.AlignCenter)
        self.lineEdit_threshold.setObjectName("lineEdit_threshold")

        self.save_data_chk = QtWidgets.QCheckBox(self.groupBox)
        self.save_data_chk.setGeometry(QtCore.QRect(60, 180, 141, 31))
        self.save_data_chk.setFont(font)
        self.save_data_chk.setObjectName("save_data_chk")

        self.groupBox_2 = QtWidgets.QGroupBox(self.tab2)
        self.groupBox_2.setGeometry(QtCore.QRect(30, 110, 261, 220))
        self.groupBox_2.setFont(font)
        self.groupBox_2.setStyleSheet(
            "background-color: qradialgradient(spread:reflect, cx:0.5, cy:0.522727, radius:0.5, fx:0.507, fy:0.516636, stop:0.244318 rgba(255, 255, 255, 255), stop:0.715909 rgba(255, 255, 255, 255), stop:0.960227 rgba(184, 254, 255, 255));")
        self.groupBox_2.setObjectName("groupBox_2")

        self.label = QtWidgets.QLabel(self.groupBox_2)
        self.label.setGeometry(QtCore.QRect(10, 30, 100, 41))
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        self.label.setFont(font)
        self.label.setObjectName("label")

        self.btn_start = QtWidgets.QPushButton(self.groupBox_2)
        self.btn_start.setGeometry(QtCore.QRect(50, 90, 161, 41))
        self.btn_start.setFont(font)
        self.btn_start.setStyleSheet(
            "background-color: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:0, stop:0 rgba(51, 204, 51, 255), stop:1 rgba(102, 255, 102, 255)); color: white; font-weight: bold;")
        self.btn_start.setObjectName("btn_start")

        self.btn_stop = QtWidgets.QPushButton(self.groupBox_2)
        self.btn_stop.setGeometry(QtCore.QRect(50, 150, 161, 41))
        self.btn_stop.setFont(font)
        self.btn_stop.setStyleSheet(
            "background-color: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:0, stop:0 rgba(204, 0, 0, 255), stop:1 rgba(255, 77, 77, 255)); color: white; font-weight: bold;")
        self.btn_stop.setObjectName("btn_stop")

        self.tabWidget.addTab(self.tab2, "")
        MainWindow.setCentralWidget(self.centralwidget)
        self.retranslateUi(MainWindow)
        self.tabWidget.setCurrentIndex(0)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "Novelda X4 - Data Collection Tool (0-5 Classes)"))
        self.groupBox.setTitle(_translate("MainWindow", "Save Data"))
        self.groupBox_2.setTitle(_translate("MainWindow", "Control Panel"))
        self.label.setText(_translate("MainWindow", "COM PORT"))
        self.btn_start.setText(_translate("MainWindow", "START"))
        self.btn_stop.setText(_translate("MainWindow", "STOP"))
        self.save_data_chk.setText(_translate("MainWindow", "Save Data"))
        self.lineEdit_threshold.setText(_translate("MainWindow", "0.03"))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab2), _translate("MainWindow", "Record Radar Data"))
