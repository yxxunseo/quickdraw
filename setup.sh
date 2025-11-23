#!/bin/bash

# 가상환경 생성 (Python 3.11 권장, 없으면 현재 버전 사용)
echo "가상환경 생성 중..."

# Python 3.11이 있는지 확인
if command -v python3.11 &> /dev/null; then
    python3.11 -m venv venv
    echo "Python 3.11 가상환경 생성 완료"
else
    python3 -m venv venv
    echo "현재 Python 버전으로 가상환경 생성 완료"
fi

# 가상환경 활성화
source venv/bin/activate

# pip 업그레이드
pip install --upgrade pip

# 패키지 설치
echo "패키지 설치 중..."
pip install -r requirements.txt

echo ""
echo "설치 완료!"
echo ""
echo "가상환경 활성화 방법:"
echo "  source venv/bin/activate"
echo ""
echo "애플리케이션 실행:"
echo "  python app.py"

