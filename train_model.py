"""
QuickDraw 모델 학습 스크립트
실제 데이터셋을 다운로드하여 모델을 학습시킵니다.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from model_loader import load_categories, create_simple_model
import gzip
import json
import ssl
import urllib.parse
import urllib.request
import tempfile

# SSL 인증서 검증 우회 
ssl_context = ssl.create_default_context()
ssl_context.check_hostname = False
ssl_context.verify_mode = ssl.CERT_NONE

def download_quickdraw_data(categories, max_samples_per_category=10000):
    """
    QuickDraw 데이터 다운로드 및 전처리
    Google Cloud Storage에서 데이터를 다운로드합니다.
    """
    print("QuickDraw 데이터 다운로드를 시작합니다...")
    print("주의: 이 작업은 시간이 오래 걸릴 수 있습니다.")
    
    # 데이터 저장 디렉토리
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    
    # 간단한 버전: 일부 카테고리만 사용 (전체 다운로드는 시간이 오래 걸림)
    selected_categories = categories[:20]  # 처음 20개만 사용
    
    X = []
    y = []
    
    for idx, category in enumerate(selected_categories):
        print(f"처리 중: {category} ({idx+1}/{len(selected_categories)})")
        
        # Google Cloud Storage URL (공백 등 특수문자 인코딩)
        category_encoded = urllib.parse.quote(category, safe='')
        url = f"https://storage.googleapis.com/quickdraw_dataset/full/simplified/{category_encoded}.ndjson"
        
        try:
            # 데이터 다운로드 (SSL 컨텍스트 사용)
            with tempfile.NamedTemporaryFile(delete=False, suffix='.ndjson') as tmp:
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req, context=ssl_context) as response:
                    with open(tmp.name, 'wb') as out_file:
                        out_file.write(response.read())
                
                # 데이터 파싱
                count = 0
                with open(tmp.name, 'r') as f:
                    for line in f:
                        if count >= max_samples_per_category:
                            break
                        
                        try:
                            drawing = json.loads(line)
                            if drawing.get('recognized', False):
                                # 벡터 데이터를 이미지로 변환
                                img = vector_to_image(drawing['drawing'])
                                X.append(img)
                                y.append(idx)
                                count += 1
                        except:
                            continue
                
                os.unlink(tmp.name)
                
        except Exception as e:
            print(f"  경고: {category} 다운로드 실패: {e}")
            continue
    
    return np.array(X), np.array(y), selected_categories

def vector_to_image(drawing, size=28):
    """벡터 데이터를 이미지로 변환"""
    img = np.zeros((size, size), dtype=np.float32)
    
    for stroke in drawing:
        if len(stroke) >= 2:
            x_coords = stroke[0]
            y_coords = stroke[1]
            
            # 좌표 정규화
            if len(x_coords) > 0:
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                
                if x_max > x_min and y_max > y_min:
                    # 스케일링
                    scale = min(size / (x_max - x_min), size / (y_max - y_min)) * 0.9
                    
                    for i in range(len(x_coords)):
                        x = int((x_coords[i] - x_min) * scale)
                        y = int((y_coords[i] - y_min) * scale)
                        x = min(max(0, x), size - 1)
                        y = min(max(0, y), size - 1)
                        img[y, x] = 1.0
    
    return img

def train_model():
    """모델 학습 - 음식 카테고리만 사용"""
    print("=== QuickDraw 모델 학습 시작 (음식 카테고리만) ===")
    
    # 음식 관련 카테고리만 선택
    food_categories = [
        'apple', 'banana', 'birthday cake', 'bread', 'broccoli', 'cake',
        'carrot', 'coffee cup', 'cookie', 'donut', 'fish', 'grapes',
        'hamburger', 'hot dog', 'ice cream', 'mushroom', 'onion',
        'pineapple', 'pizza', 'potato', 'sandwich', 'steak', 'strawberry',
        'teapot', 'watermelon', 'wine bottle', 'wine glass'
    ]
    
    print(f"\n음식 카테고리 {len(food_categories)}개 선택:")
    print(f"  {', '.join(food_categories[:10])}...")
    
    # 데이터 다운로드 및 전처리
    print("\n1. 데이터 다운로드 중...")
    X, y, categories = download_quickdraw_data(food_categories, max_samples_per_category=5000)
    
    if len(X) == 0:
        print("오류: 데이터를 다운로드할 수 없습니다.")
        print("대안: 간단한 더미 데이터로 모델 구조만 생성합니다.")
        return
    
    print(f"\n다운로드 완료: {len(X)}개 샘플, {len(categories)}개 카테고리")
    
    # 데이터 전처리
    X = X.reshape(-1, 28, 28, 1)
    X = X.astype('float32')
    
    # 레이블 원-핫 인코딩
    num_classes = len(categories)
    y = keras.utils.to_categorical(y, num_classes)
    
    # 데이터 분할
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 모델 생성
    print("\n2. 모델 생성 중...")
    model = create_simple_model(num_classes)
    model.summary()
    
    # 콜백 설정
    checkpoint = keras.callbacks.ModelCheckpoint(
        'models/quickdraw_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        verbose=1
    )
    
    # 모델 학습
    print("\n3. 모델 학습 중...")
    history = model.fit(
        X_train, y_train,
        batch_size=128,
        epochs=20,
        validation_data=(X_test, y_test),
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )
    
    # 평가
    print("\n4. 모델 평가 중...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"테스트 정확도: {test_accuracy:.4f}")
    
    # 카테고리 저장
    with open('models/categories.txt', 'w', encoding='utf-8') as f:
        for cat in categories:
            f.write(cat + '\n')
    
    print("\n=== 학습 완료 ===")
    print(f"모델 저장 위치: models/quickdraw_model.h5")

if __name__ == '__main__':
    # 모델 디렉토리 생성
    os.makedirs('models', exist_ok=True)
    
    train_model()

