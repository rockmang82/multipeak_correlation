#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
플라즈마 OES 샘플 데이터 생성기
테스트용 .dat 파일을 생성합니다.
"""

import numpy as np
import pandas as pd


def generate_sample_data(filename='sample_oes_data.dat', n_timepoints=200):
    """
    샘플 플라즈마 OES 데이터 생성

    Args:
        filename: 저장할 파일명
        n_timepoints: 시간 포인트 개수
    """
    # 시간 배열 (0.5초 간격)
    time_array = np.arange(0.5, 0.5 + n_timepoints * 0.5, 0.5)

    # 파장 배열 (200.0 ~ 800.0nm, 0.5nm 간격)
    wavelengths = np.arange(200.0, 800.5, 0.5)
    n_wavelengths = len(wavelengths)

    # 기본 스펙트럼 생성 (가우시안 피크들)
    base_spectrum = np.zeros(n_wavelengths)

    # 주요 발광선 추가
    peaks = [
        (486.1, 5000, 10),   # Hβ (수소)
        (656.3, 8000, 15),   # Hα (수소)
        (777.4, 3000, 12),   # 산소
        (391.4, 2000, 8),    # N+
        (500.0, 1500, 20),   # 연속 스펙트럼
    ]

    for center, amplitude, width in peaks:
        idx = np.argmin(np.abs(wavelengths - center))
        base_spectrum += amplitude * np.exp(-0.5 * ((wavelengths - center) / width) ** 2)

    # 배경 노이즈
    base_spectrum += 500 + 200 * np.random.rand(n_wavelengths)

    # 시간에 따른 변화 생성
    intensity_matrix = np.zeros((n_timepoints, n_wavelengths))

    for i, t in enumerate(time_array):
        # 시간에 따른 전체 강도 변조 (주기적 변화)
        overall_modulation = 1.0 + 0.3 * np.sin(2 * np.pi * t / 20)

        # Hβ (486.1nm) 특정 변화 - 느린 주기
        hbeta_modulation = 1.0 + 0.5 * np.sin(2 * np.pi * t / 30)

        # Hα (656.3nm) 특정 변화 - 빠른 주기 (상관관계 테스트)
        halpha_modulation = 1.0 + 0.4 * np.sin(2 * np.pi * t / 15 + np.pi/4)

        # 스펙트럼 복사
        spectrum = base_spectrum.copy()

        # 각 피크에 개별 변조 적용
        for center, amplitude, width in peaks:
            idx_range = np.abs(wavelengths - center) <= width * 3

            if np.abs(center - 486.1) < 1:  # Hβ
                spectrum[idx_range] *= hbeta_modulation
            elif np.abs(center - 656.3) < 1:  # Hα
                spectrum[idx_range] *= halpha_modulation
            else:
                spectrum[idx_range] *= overall_modulation

        # 전체 스펙트럼에 노이즈 추가
        spectrum += np.random.normal(0, 50, n_wavelengths)
        spectrum = np.maximum(spectrum, 0)  # 음수 제거

        intensity_matrix[i, :] = spectrum

    # 데이터프레임 생성
    columns = ['Name', 'Run Time'] + [f'{wl:.1f}' for wl in wavelengths]
    data = pd.DataFrame(
        data=np.column_stack([
            ['A'] * n_timepoints,
            time_array,
            intensity_matrix
        ]),
        columns=columns
    )

    # .dat 파일로 저장 (탭 구분)
    data.to_csv(filename, sep='\t', index=False, encoding='utf-8')
    print(f"샘플 데이터 생성 완료: {filename}")
    print(f"- 시간 포인트: {n_timepoints}개")
    print(f"- 파장 범위: {wavelengths[0]:.1f} ~ {wavelengths[-1]:.1f} nm")
    print(f"- 파일 크기: {len(data.columns)}열 × {len(data)}행")


if __name__ == '__main__':
    generate_sample_data('sample_oes_data.dat', n_timepoints=200)
