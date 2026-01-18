# 플라즈마 OES 데이터 분석기 - Rolling Pairwise Correlation

플라즈마 OES(Optical Emission Spectroscopy) 데이터를 스펙트럼/시계열 두 관점으로 시각화하고, 두 파장 간 Rolling Pairwise Correlation을 실시간 계산하는 PyQt5 GUI 애플리케이션입니다.

## 주요 기능

- **듀얼 뷰 시각화**: 스펙트럼 뷰어 + 시계열 분석
- **Rolling Correlation**: 두 파장 간 시간 의존적 상관관계 분석
- **실시간 업데이트**: 파장/시간 선택 시 즉시 그래프 갱신
- **인터랙티브 UI**: PyQt5 기반 직관적 인터페이스

## 설치 방법

```bash
# 필요한 패키지 설치
pip install -r requirements.txt
```

## 사용 방법

### 1. 애플리케이션 실행

```bash
python plasma_oes_rolling_correlation.py
```

### 2. 샘플 데이터 생성 (선택사항)

```bash
python sample_data_generator.py
```

### 3. 데이터 파일 형식

`.dat` 파일 (탭 구분 텍스트):
```
Name    Run Time    200.0    200.5    201.0    ...    800.0
A       0.5         1234     1235     1240     ...    890
A       1.0         1250     1260     1255     ...    900
```

- 1열: Name (무시됨)
- 2열: Run Time (초)
- 3~1203열: 200.0~800.0nm 파장별 강도 (0.5nm 간격)

## 기능 상세

### 그래프 A: 스펙트럼 뷰어
- 선택된 시간의 전체 스펙트럼 표시
- 선택된 파장 위치를 수직선으로 표시

### 그래프 B: 시계열 & Correlation
- 듀얼 Y축: Intensity (좌) + Correlation (우)
- Rolling window correlation 실시간 계산
- 선택 시간에 수직선 및 값 주석 표시

### 파장 선택
- 200~800nm 범위 내 두 개 파장 선택
- ±1nm 범위 평균으로 노이즈 감소

### Window Size 설정
- Rolling correlation 계산용 윈도우 크기 (10~100)
- 작을수록 빠른 변화 감지, 클수록 안정적

## 기술 스택

- Python 3.8+
- PyQt5 (GUI)
- Matplotlib (그래프 시각화)
- Pandas (Rolling correlation 계산)
- NumPy (수치 연산)

## 라이선스

MIT License
