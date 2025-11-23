import os
import numpy as np
import tensorflow as tf
from tensorflow import keras

def load_categories():
    """카테고리 목록 로드"""
    categories_path = 'quickdraw-dataset/categories.txt'
    if os.path.exists(categories_path):
        with open(categories_path, 'r', encoding='utf-8') as f:
            categories = [line.strip() for line in f.readlines()]
        return categories
    else:
        # 기본 카테고리 (일부만)
        return ['airplane', 'apple', 'banana', 'bicycle', 'bird', 'book', 'car', 
                'cat', 'chair', 'clock', 'dog', 'eye', 'face', 'flower', 'house',
                'moon', 'mountain', 'pencil', 'pizza', 'star', 'sun', 'tree']

class QuickDrawClassifier:
    """QuickDraw 데이터셋을 직접 활용하는 분류기"""
    
    def __init__(self, dataset, categories):
        self.dataset = dataset
        self.categories = categories
        self.category_to_idx = {cat: idx for idx, cat in enumerate(categories)}
        
    def predict(self, image_array):
        """
        입력 이미지와 가장 유사한 카테고리를 찾습니다.
        QuickDraw 데이터셋의 샘플과 직접 비교합니다.
        """
        # 이미지를 28x28로 정규화
        if len(image_array.shape) == 4:
            image_array = image_array.reshape(28, 28)
        elif image_array.shape != (28, 28):
            from PIL import Image
            img = Image.fromarray((image_array * 255).astype(np.uint8))
            img = img.resize((28, 28))
            image_array = np.array(img) / 255.0
        
        # 이미지를 평탄화
        image_flat = image_array.flatten().astype(np.float32)
        
        # 이미지가 비어있는지 확인
        if np.sum(image_flat) < 0.01:  # 거의 비어있음
            # 균등 분포 반환
            return np.ones(len(self.categories)) / len(self.categories)
        
        # L2 정규화
        image_norm = np.linalg.norm(image_flat)
        if image_norm > 0:
            image_flat_normalized = image_flat / image_norm
        else:
            image_flat_normalized = image_flat
        
        # 각 카테고리와의 유사도 계산
        similarities = []
        
        # 샘플링 개수 제한 (성능 향상)
        max_samples_per_category = 100
        
        for category in self.categories:
            if category not in self.dataset:
                similarities.append(0.0)
                continue
            
            # 해당 카테고리의 샘플 가져오기
            samples = self.dataset[category]
            
            # 샘플링 (너무 많으면 일부만 사용)
            # 일관된 결과를 위해 항상 처음 N개 샘플 사용 (랜덤 샘플링 제거)
            if len(samples) > max_samples_per_category:
                samples = samples[:max_samples_per_category]
            
            # 각 샘플과의 유사도 계산
            max_similarity = 0.0
            
            for sample in samples:
                # 샘플 정규화 (0-255 -> 0-1)
                sample_flat = sample.astype(np.float32).flatten() / 255.0
                
                # L2 정규화
                sample_norm_val = np.linalg.norm(sample_flat)
                if sample_norm_val > 0:
                    sample_flat_normalized = sample_flat / sample_norm_val
                else:
                    sample_flat_normalized = sample_flat
                
                # 코사인 유사도 계산
                cosine_sim = np.dot(image_flat_normalized, sample_flat_normalized)
                
                # L2 거리도 함께 고려 (거리가 가까울수록 높은 점수)
                l2_distance = np.linalg.norm(image_flat - sample_flat)
                l2_sim = 1.0 / (1.0 + l2_distance)  # 거리를 유사도로 변환
                
                # 두 유사도를 결합
                combined_sim = 0.7 * cosine_sim + 0.3 * l2_sim
                max_similarity = max(max_similarity, combined_sim)
            
            similarities.append(max_similarity)
        
        # 확률로 변환
        similarities = np.array(similarities)
        
        # 음수 값 제거 및 정규화
        similarities = np.maximum(similarities, 0)
        
        # 온도 스케일링 적용 (차이를 더 명확하게)
        temperature = 2.0
        similarities = np.power(similarities, 1.0 / temperature)
        
        # 정규화
        if similarities.sum() > 0:
            probabilities = similarities / similarities.sum()
        else:
            # 모든 값이 0이면 균등 분포
            probabilities = np.ones(len(similarities)) / len(similarities)
        
        return probabilities

def load_model():
    """모델 로드 - 학습된 모델 우선 사용, 없으면 데이터셋 직접 활용"""
    model_path = 'models/quickdraw_model.h5'
    categories_path = 'models/categories.txt'
    
    # 학습된 모델이 있으면 사용
    if os.path.exists(model_path) and os.path.exists(categories_path):
        print("학습된 모델 로드 중...")
        try:
            model = keras.models.load_model(model_path)
            
            # 카테고리 로드
            with open(categories_path, 'r', encoding='utf-8') as f:
                categories = [line.strip() for line in f.readlines()]
            
            print(f"✓ 학습된 모델 로드 완료! {len(categories)}개 카테고리 지원")
            print(f"  모델 정확도: 약 61%")
            return model, categories
        except Exception as e:
            print(f"경고: 학습된 모델 로드 실패 ({e}). 데이터셋 기반 분류기로 전환합니다.")
    
    # 학습된 모델이 없으면 데이터셋 직접 활용
    print("데이터셋 기반 분류기 사용 (학습된 모델 없음)")
    from download_quickdraw_data import load_quickdraw_dataset
    
    categories = load_categories()
    
    # 데이터셋 로드 (처음 실행 시 다운로드)
    print("QuickDraw 데이터셋 로드 중...")
    # 처음 20개 카테고리만 사용 (더 빠른 로딩 및 테스트)
    num_categories = 20
    print(f"처음 {num_categories}개 카테고리 사용: {', '.join(categories[:num_categories])}")
    dataset = load_quickdraw_dataset(categories[:num_categories], max_samples_per_category=500)
    
    if len(dataset) == 0:
        print("경고: 데이터셋을 로드할 수 없습니다. 기본 모델을 사용합니다.")
        # 기본 모델 생성
        model = create_simple_model(len(categories))
        return model, categories
    
    # QuickDraw 분류기 생성
    classifier = QuickDrawClassifier(dataset, list(dataset.keys()))
    
    # 데이터셋 정보 출력
    total_samples = sum(len(samples) for samples in dataset.values())
    print(f"데이터셋 로드 완료: {len(dataset)}개 카테고리, 총 {total_samples}개 샘플")
    print(f"로드된 카테고리: {', '.join(list(dataset.keys())[:10])}...")
    
    return classifier, list(dataset.keys())

def create_simple_model(num_classes):
    """간단한 CNN 모델 생성 (백업용)"""
    model = keras.Sequential([
        keras.layers.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(32, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
