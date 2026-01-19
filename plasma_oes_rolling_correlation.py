#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
플라즈마 OES 데이터 분석기 - Rolling Pairwise Correlation
PyQt5 GUI 애플리케이션
"""

import sys
import numpy as np
import pandas as pd
from typing import Tuple, Optional
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QDoubleSpinBox, QSpinBox, QCheckBox,
    QFileDialog, QMessageBox, QGroupBox, QSizePolicy
)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt


class PlasmaOESAnalyzer(QMainWindow):
    """플라즈마 OES 데이터 분석 메인 윈도우"""

    def __init__(self):
        super().__init__()

        # 데이터 변수 초기화
        self.time_data: Optional[np.ndarray] = None
        self.wavelengths: Optional[np.ndarray] = None
        self.intensity_matrix: Optional[np.ndarray] = None
        self.correlation_data: Optional[np.ndarray] = None

        # UI 초기화
        self.init_ui()

    def init_ui(self):
        """UI 구성 요소 초기화"""
        self.setWindowTitle("플라즈마 OES 데이터 분석기")
        self.setGeometry(100, 100, 1200, 600)

        # 중앙 위젯
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 메인 레이아웃 (가로 분할)
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # 좌측 패널 생성
        left_panel = self.create_left_panel()
        left_panel.setMaximumWidth(200)
        main_layout.addWidget(left_panel)

        # 우측 그래프 영역 생성
        right_panel = self.create_right_panel()
        main_layout.addWidget(right_panel, stretch=1)

    def create_left_panel(self) -> QWidget:
        """좌측 제어 패널 생성"""
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)

        # === 파일 열기 섹션 ===
        file_group = QGroupBox("파일 열기")
        file_layout = QVBoxLayout()
        self.load_button = QPushButton("Browse...")
        self.load_button.clicked.connect(self.load_data)
        file_layout.addWidget(self.load_button)
        file_group.setLayout(file_layout)
        layout.addWidget(file_group)

        # === 파장 설정 섹션 ===
        wavelength_group = QGroupBox("파장 설정")
        wavelength_layout = QVBoxLayout()

        # 파장 1
        wavelength_layout.addWidget(QLabel("파장 1 (nm):"))
        self.wavelength1_spinbox = QDoubleSpinBox()
        self.wavelength1_spinbox.setRange(200.0, 800.0)
        self.wavelength1_spinbox.setSingleStep(0.1)
        self.wavelength1_spinbox.setValue(486.1)
        self.wavelength1_spinbox.setDecimals(1)
        self.wavelength1_spinbox.editingFinished.connect(self.on_wavelength_changed)
        wavelength_layout.addWidget(self.wavelength1_spinbox)

        self.wavelength1_checkbox = QCheckBox("표시")
        self.wavelength1_checkbox.setChecked(True)
        self.wavelength1_checkbox.stateChanged.connect(self.update_all_plots)
        wavelength_layout.addWidget(self.wavelength1_checkbox)

        wavelength_layout.addSpacing(10)

        # 파장 2
        wavelength_layout.addWidget(QLabel("파장 2 (nm):"))
        self.wavelength2_spinbox = QDoubleSpinBox()
        self.wavelength2_spinbox.setRange(200.0, 800.0)
        self.wavelength2_spinbox.setSingleStep(0.1)
        self.wavelength2_spinbox.setValue(656.3)
        self.wavelength2_spinbox.setDecimals(1)
        self.wavelength2_spinbox.editingFinished.connect(self.on_wavelength_changed)
        wavelength_layout.addWidget(self.wavelength2_spinbox)

        self.wavelength2_checkbox = QCheckBox("표시")
        self.wavelength2_checkbox.setChecked(True)
        self.wavelength2_checkbox.stateChanged.connect(self.update_all_plots)
        wavelength_layout.addWidget(self.wavelength2_checkbox)

        wavelength_group.setLayout(wavelength_layout)
        layout.addWidget(wavelength_group)

        # === 분석 설정 섹션 ===
        analysis_group = QGroupBox("분석 설정")
        analysis_layout = QVBoxLayout()

        analysis_layout.addWidget(QLabel("Window Size:"))
        self.window_size_spinbox = QSpinBox()
        self.window_size_spinbox.setRange(10, 100)
        self.window_size_spinbox.setValue(30)
        self.window_size_spinbox.setSingleStep(1)
        self.window_size_spinbox.editingFinished.connect(self.on_window_size_changed)
        analysis_layout.addWidget(self.window_size_spinbox)
        analysis_layout.addWidget(QLabel("(10-100)"))

        analysis_group.setLayout(analysis_layout)
        layout.addWidget(analysis_group)

        # === 시간 선택 섹션 ===
        time_group = QGroupBox("시간 선택")
        time_layout = QVBoxLayout()

        time_layout.addWidget(QLabel("Time (sec):"))
        self.time_spinbox = QDoubleSpinBox()
        self.time_spinbox.setRange(0.0, 1000.0)
        self.time_spinbox.setSingleStep(0.5)
        self.time_spinbox.setValue(0.5)
        self.time_spinbox.setDecimals(2)
        self.time_spinbox.editingFinished.connect(self.on_time_changed)
        time_layout.addWidget(self.time_spinbox)

        time_group.setLayout(time_layout)
        layout.addWidget(time_group)

        # 나머지 공간 채우기
        layout.addStretch()

        return panel

    def create_right_panel(self) -> QWidget:
        """우측 그래프 영역 생성"""
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)

        # 그래프 A: 스펙트럼
        self.spectrum_figure = Figure(figsize=(8, 2.5), facecolor='white')
        self.spectrum_canvas = FigureCanvas(self.spectrum_figure)
        self.spectrum_ax = self.spectrum_figure.add_subplot(111)
        layout.addWidget(self.spectrum_canvas)

        # 그래프 B: 시계열 & Correlation
        self.timeseries_figure = Figure(figsize=(8, 2.5), facecolor='white')
        self.timeseries_canvas = FigureCanvas(self.timeseries_figure)
        self.timeseries_ax1 = self.timeseries_figure.add_subplot(111)
        self.timeseries_ax2 = self.timeseries_ax1.twinx()  # 듀얼 Y축
        layout.addWidget(self.timeseries_canvas)

        return panel

    # === 데이터 관련 메서드 ===

    def load_data(self):
        """파일 다이얼로그로 .dat 파일 로드"""
        try:
            filepath, _ = QFileDialog.getOpenFileName(
                self, "데이터 파일 열기", "", "DAT Files (*.dat);;All Files (*)"
            )
            if not filepath:
                return

            self.time_data, self.wavelengths, self.intensity_matrix = \
                self.parse_dat_file(filepath)

            # 시간 스핀박스 범위 업데이트
            self.time_spinbox.setRange(self.time_data.min(), self.time_data.max())
            time_step = self.time_data[1] - self.time_data[0] if len(self.time_data) > 1 else 0.5
            self.time_spinbox.setSingleStep(time_step)
            self.time_spinbox.setValue(self.time_data[0])

            # 그래프 업데이트
            self.update_all_plots()

        except FileNotFoundError:
            QMessageBox.critical(self, "에러", "파일을 찾을 수 없습니다.")
        except ValueError as e:
            QMessageBox.critical(self, "파싱 에러", f"파일 형식이 올바르지 않습니다:\n{e}")
        except Exception as e:
            QMessageBox.critical(self, "에러", f"파일 로드 중 오류 발생:\n{e}")

    def parse_dat_file(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        .dat 파일 파싱

        Returns:
            (time_array, wavelength_array, intensity_matrix)
            time_array: (N,) - 시간 데이터
            wavelength_array: (1201,) - 200.0 ~ 800.0 nm (0.5nm 간격)
            intensity_matrix: (N, 1201) - 강도 데이터
        """
        # 파일 읽기 (탭 구분, 헤더 있음)
        df = pd.read_csv(filepath, sep='\t', encoding='utf-8')

        # 첫 번째 열(Name) 제거, 두 번째 열(Run Time) 추출
        time_array = df.iloc[:, 1].values.astype(float)

        # 나머지 열들이 파장별 강도 데이터
        wavelength_columns = df.columns[2:]
        wavelength_array = np.array([float(col) for col in wavelength_columns])
        intensity_matrix = df.iloc[:, 2:].values.astype(float)

        return time_array, wavelength_array, intensity_matrix

    def get_intensity_at_wavelength(self, wavelength: float) -> np.ndarray:
        """
        특정 파장 ±1nm 범위의 평균 Intensity 시계열 반환

        Args:
            wavelength: 대상 파장 (nm)

        Returns:
            intensity_series: 시간에 따른 평균 강도 배열
        """
        if self.wavelengths is None or self.intensity_matrix is None:
            return np.array([])

        # ±1nm 범위 마스크
        mask = (self.wavelengths >= wavelength - 1.0) & (self.wavelengths <= wavelength + 1.0)

        # 각 시간대별로 해당 범위 평균 계산
        intensity_series = self.intensity_matrix[:, mask].mean(axis=1)

        return intensity_series

    def calculate_correlation(self) -> np.ndarray:
        """현재 설정으로 Rolling Correlation 계산"""
        wavelength1 = self.wavelength1_spinbox.value()
        wavelength2 = self.wavelength2_spinbox.value()
        window_size = self.window_size_spinbox.value()

        intensity1 = self.get_intensity_at_wavelength(wavelength1)
        intensity2 = self.get_intensity_at_wavelength(wavelength2)

        if len(intensity1) == 0 or len(intensity2) == 0:
            return np.array([])

        return self.calculate_rolling_correlation(intensity1, intensity2, window_size)

    @staticmethod
    def calculate_rolling_correlation(intensity1: np.ndarray,
                                       intensity2: np.ndarray,
                                       window_size: int) -> np.ndarray:
        """
        두 파장의 Intensity 시계열에 대한 Rolling Correlation 계산

        Args:
            intensity1: 파장1의 시계열 강도 배열
            intensity2: 파장2의 시계열 강도 배열
            window_size: 롤링 윈도우 크기 (데이터 포인트 개수)

        Returns:
            correlation_series: 롤링 상관계수 배열 (초기 W-1개는 NaN)
        """
        series1 = pd.Series(intensity1)
        series2 = pd.Series(intensity2)

        # min_periods=window_size로 설정하여 t < W 구간은 NaN
        correlation_series = series1.rolling(
            window=window_size,
            min_periods=window_size
        ).corr(series2)

        return correlation_series.values

    # === 그래프 관련 메서드 ===

    def update_spectrum_plot(self):
        """그래프 A 업데이트 (선택 시간의 스펙트럼)"""
        if self.time_data is None or self.wavelengths is None or self.intensity_matrix is None:
            return

        # 선택된 시간에 가장 가까운 인덱스 찾기
        current_time = self.time_spinbox.value()
        time_idx = np.argmin(np.abs(self.time_data - current_time))
        actual_time = self.time_data[time_idx]

        # 해당 시간의 스펙트럼 데이터
        spectrum = self.intensity_matrix[time_idx, :]

        # 그래프 클리어
        self.spectrum_ax.clear()

        # 스펙트럼 라인 플롯
        self.spectrum_ax.plot(self.wavelengths, spectrum,
                             color='#1f77b4', linewidth=1.5, label='Spectrum')

        # 파장1 마커 (빨간색 수직선)
        if self.wavelength1_checkbox.isChecked():
            wl1 = self.wavelength1_spinbox.value()
            self.spectrum_ax.axvline(wl1, color='#FF0000', linestyle='--',
                                    linewidth=1.5, alpha=0.7, label=f'λ₁={wl1}nm')

        # 파장2 마커 (초록색 수직선)
        if self.wavelength2_checkbox.isChecked():
            wl2 = self.wavelength2_spinbox.value()
            self.spectrum_ax.axvline(wl2, color='#00AA00', linestyle='--',
                                    linewidth=1.5, alpha=0.7, label=f'λ₂={wl2}nm')

        # 축 레이블 및 타이틀
        self.spectrum_ax.set_xlabel('Wavelength (nm)', fontsize=10)
        self.spectrum_ax.set_ylabel('Emission Intensity (a.u.)', fontsize=10)
        self.spectrum_ax.set_title(f'Spectrum at t = {actual_time:.2f}s', fontsize=11, fontweight='bold')
        self.spectrum_ax.set_xlim(200, 800)
        self.spectrum_ax.grid(True, linestyle=':', alpha=0.3, color='gray')
        self.spectrum_ax.legend(loc='upper right', fontsize=8)

        # 캔버스 업데이트
        self.spectrum_figure.tight_layout()
        self.spectrum_canvas.draw()

    def update_timeseries_plot(self):
        """그래프 B 업데이트 (시계열 + Correlation + 수직선)"""
        if self.time_data is None:
            return

        # 데이터 계산
        wavelength1 = self.wavelength1_spinbox.value()
        wavelength2 = self.wavelength2_spinbox.value()
        intensity1 = self.get_intensity_at_wavelength(wavelength1)
        intensity2 = self.get_intensity_at_wavelength(wavelength2)
        correlation = self.calculate_correlation()

        # 그래프 클리어
        self.timeseries_ax1.clear()
        self.timeseries_ax2.clear()

        # 파장1 Intensity (빨강, 좌측 Y축)
        if self.wavelength1_checkbox.isChecked() and len(intensity1) > 0:
            self.timeseries_ax1.plot(self.time_data, intensity1,
                                    color='#FF6B6B', linewidth=1.5,
                                    label=f'λ₁={wavelength1:.1f}nm')

        # 파장2 Intensity (초록, 좌측 Y축)
        if self.wavelength2_checkbox.isChecked() and len(intensity2) > 0:
            self.timeseries_ax1.plot(self.time_data, intensity2,
                                    color='#4ECDC4', linewidth=1.5,
                                    label=f'λ₂={wavelength2:.1f}nm')

        # Correlation (보라, 우측 Y축)
        if len(correlation) > 0:
            self.timeseries_ax2.plot(self.time_data, correlation,
                                    color='#9B59B6', linewidth=2.0,
                                    label='ρ(t)')
            self.timeseries_ax2.set_ylim(-1.0, 1.0)

        # 선택된 시간에 수직선 및 주석
        current_time = self.time_spinbox.value()
        time_idx = np.argmin(np.abs(self.time_data - current_time))
        actual_time = self.time_data[time_idx]

        # 수직선
        self.timeseries_ax1.axvline(actual_time, color='#555555',
                                   linestyle=':', linewidth=1.0, alpha=0.7)

        # 교차점 값 주석
        if self.wavelength1_checkbox.isChecked() and len(intensity1) > 0:
            i1_val = intensity1[time_idx]
            self.timeseries_ax1.annotate(f'I₁={i1_val:.1f}',
                                        xy=(actual_time, i1_val),
                                        xytext=(5, 5),
                                        textcoords='offset points',
                                        fontsize=9, color='#FF6B6B',
                                        bbox=dict(boxstyle='round,pad=0.3',
                                                 facecolor='white',
                                                 edgecolor='#FF6B6B',
                                                 alpha=0.8))

        if self.wavelength2_checkbox.isChecked() and len(intensity2) > 0:
            i2_val = intensity2[time_idx]
            self.timeseries_ax1.annotate(f'I₂={i2_val:.1f}',
                                        xy=(actual_time, i2_val),
                                        xytext=(5, -15),
                                        textcoords='offset points',
                                        fontsize=9, color='#4ECDC4',
                                        bbox=dict(boxstyle='round,pad=0.3',
                                                 facecolor='white',
                                                 edgecolor='#4ECDC4',
                                                 alpha=0.8))

        if len(correlation) > 0 and not np.isnan(correlation[time_idx]):
            corr_val = correlation[time_idx]
            self.timeseries_ax2.annotate(f'ρ={corr_val:.3f}',
                                        xy=(actual_time, corr_val),
                                        xytext=(5, 0),
                                        textcoords='offset points',
                                        fontsize=9, color='#9B59B6',
                                        fontweight='bold',
                                        bbox=dict(boxstyle='round,pad=0.3',
                                                 facecolor='white',
                                                 edgecolor='#9B59B6',
                                                 alpha=0.8))

        # 축 레이블 및 타이틀
        self.timeseries_ax1.set_xlabel('Run Time (sec)', fontsize=10)
        self.timeseries_ax1.set_ylabel('Intensity (a.u.)', fontsize=10, color='black')
        self.timeseries_ax2.set_ylabel('Correlation ρ(t)', fontsize=10, color='#9B59B6')
        self.timeseries_ax1.set_title('Time Series & Correlation', fontsize=11, fontweight='bold')

        # Y2축 색상
        self.timeseries_ax2.tick_params(axis='y', labelcolor='#9B59B6')

        # 그리드
        self.timeseries_ax1.grid(True, linestyle=':', alpha=0.3, color='gray')

        # 범례 (두 축 통합)
        lines1, labels1 = self.timeseries_ax1.get_legend_handles_labels()
        lines2, labels2 = self.timeseries_ax2.get_legend_handles_labels()
        self.timeseries_ax1.legend(lines1 + lines2, labels1 + labels2,
                                  loc='upper right', fontsize=8)

        # 캔버스 업데이트
        self.timeseries_figure.tight_layout()
        self.timeseries_canvas.draw()

    def update_all_plots(self):
        """모든 그래프 갱신"""
        self.update_spectrum_plot()
        self.update_timeseries_plot()

    # === 이벤트 핸들러 ===

    def on_wavelength_changed(self):
        """파장 입력 Enter 시 호출"""
        self.update_all_plots()

    def on_window_size_changed(self):
        """Window Size Enter 시 호출"""
        self.update_all_plots()

    def on_time_changed(self):
        """시간 입력 Enter 시 호출 - 그래프 A, B 모두 업데이트"""
        self.update_all_plots()


def main():
    """메인 실행 함수"""
    app = QApplication(sys.argv)

    # 애플리케이션 스타일 설정
    app.setStyle('Fusion')

    # 메인 윈도우 생성 및 표시
    analyzer = PlasmaOESAnalyzer()
    analyzer.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
