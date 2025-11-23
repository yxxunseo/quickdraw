# QuickDraw 그림 판정기

QuickDraw 데이터셋을 사용하여 그림판에서 그린 그림을 실시간으로 판정하는 웹 애플리케이션입니다.

## 기능

- HTML5 Canvas 기반 그림판
- 딥러닝 모델을 통한 실시간 그림 분류
- 상위 5개 예측 결과와 신뢰도 표시
- 모바일 기기 지원 (터치 입력)

## 설치 방법

### 1. 가상환경 생성 및 패키지 설치 (권장)

Python 3.13에서는 TensorFlow 설치에 문제가 있을 수 있습니다. 가상환경 사용을 권장합니다:

```bash
# 방법 1: 자동 설치 스크립트 사용
./setup.sh

# 방법 2: 수동 설치
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

**참고**: Python 3.11을 사용하는 것이 가장 안정적입니다. Python 3.11이 설치되어 있다면:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. 애플리케이션 실행

가상환경이 활성화된 상태에서:

```bash
python app.py
```

브라우저에서 `http://localhost:5001` 또는 `http://127.0.0.1:5001`로 접속하세요.

### 3. 데이터셋 다운로드

프로그램을 처음 실행하면 필요한 QuickDraw 데이터를 자동으로 다운로드합니다.
수동으로 다운로드하려면:

```bash
python -c "from download_quickdraw_data import load_quickdraw_dataset; from model_loader import load_categories; load_quickdraw_dataset(load_categories()[:50], 500)"
```

## 사용 방법

1. 웹 페이지에서 그림판에 그림을 그립니다.
2. "판정하기" 버튼을 클릭합니다.
3. 오른쪽에 상위 5개 예측 결과가 표시됩니다.
4. "지우기" 버튼으로 그림을 지울 수 있습니다.

## 프로젝트 구조

```
quickdraw/
├── app.py                      # Flask 메인 애플리케이션
├── model_loader.py             # 모델 로드 및 분류기
├── download_quickdraw_data.py   # QuickDraw 데이터 다운로드
├── train_model.py              # 모델 학습 스크립트 (선택사항)
├── requirements.txt            # Python 패키지 의존성
├── templates/
│   └── index.html             # 웹 UI
├── data/                      # 다운로드된 QuickDraw 데이터
└── quickdraw-dataset/         # QuickDraw 데이터셋 정보
```

## 작동 방식

- **분류 방법**: QuickDraw 데이터셋의 numpy bitmap 파일을 직접 활용
- **유사도 계산**: 코사인 유사도를 사용하여 입력 이미지와 가장 유사한 카테고리 찾기
- **입력 크기**: 28x28 그레이스케일 이미지
- **지원 카테고리**: 처음 50개 카테고리 (확장 가능)

## 참고사항

- **데이터셋 직접 활용**: 이 프로그램은 모델 학습 없이 QuickDraw 데이터셋의 numpy bitmap 파일을 직접 다운로드하여 사용합니다.
- 첫 실행 시 필요한 데이터를 자동으로 다운로드합니다 (처음 50개 카테고리, 카테고리당 500개 샘플).
- 다운로드된 데이터는 `data/` 디렉토리에 저장되며, 다음 실행 시 재사용됩니다.
- 카테고리 목록은 `quickdraw-dataset/categories.txt`에서 로드됩니다.
- 분류는 코사인 유사도를 기반으로 수행됩니다.

## 문제 해결

### Python 버전 문제

Python 3.13을 사용 중이고 TensorFlow 설치에 문제가 있다면:

1. 가상환경 사용 (권장)
2. 또는 Python 3.11로 다운그레이드

### 데이터셋 다운로드 문제

인터넷 연결이 필요합니다. 데이터는 Google Cloud Storage에서 자동으로 다운로드됩니다.
다운로드가 실패하면 네트워크 연결을 확인하거나 나중에 다시 시도하세요.

### 포트가 이미 사용 중인 경우

`app.py`의 마지막 줄에서 포트 번호를 변경할 수 있습니다:

```python
app.run(debug=True, host='0.0.0.0', port=5001)  # 포트 변경
```

## 라이선스

이 프로젝트는 QuickDraw 데이터셋을 사용하며, 데이터셋은 Creative Commons Attribution 4.0 International 라이선스를 따릅니다.
