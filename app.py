from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
from PIL import Image
import io
import base64
import os
import threading
from model_loader import load_model

app = Flask(__name__)
CORS(app)

# 모델 로드
model = None
categories = []
model_loading = False
model_ready = False

def init_model():
    """모델을 백그라운드에서 로드"""
    global model, categories, model_loading, model_ready
    
    if model_loading:
        return  # 이미 로딩 중
    
    model_loading = True
    
    def load_in_background():
        global model, categories, model_ready
        try:
            print("QuickDraw 데이터셋 로드 시작 (백그라운드)...")
            model, categories = load_model()
            model_ready = True
            print(f"\n✓ 모델 로드 완료! {len(categories)}개 카테고리 지원")
        except Exception as e:
            print(f"\n✗ 모델 로드 오류: {e}")
            model_ready = False
    
    # 별도 스레드에서 로드
    thread = threading.Thread(target=load_in_background, daemon=True)
    thread.start()
    print("서버가 시작되었습니다. 데이터는 백그라운드에서 로드 중입니다...")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/status', methods=['GET'])
def status():
    """모델 로드 상태 확인"""
    return jsonify({
        'ready': model_ready,
        'loading': model_loading,
        'categories_count': len(categories) if categories else 0
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 클라이언트로부터 이미지 데이터 받기
        data = request.json
        image_data = data.get('image')
        
        # base64 디코딩
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('L')
        
        # 이미지 전처리
        image = image.resize((28, 28))
        image_array = np.array(image) / 255.0
        
        # 디버깅: 이미지 통계 확인
        print(f"[DEBUG] 이미지 통계 - min: {image_array.min():.3f}, max: {image_array.max():.3f}, mean: {image_array.mean():.3f}, sum: {image_array.sum():.3f}")
        
        # 캔버스는 검은 선(0)에 흰 배경(1)이지만, QuickDraw 데이터는 흰 선(1)에 검은 배경(0)이므로 반전 필요
        image_array = 1.0 - image_array  # 반전: 검은 선 -> 흰 선, 흰 배경 -> 검은 배경
        
        # 대비 향상 (선을 더 명확하게)
        image_array = np.clip(image_array * 1.5, 0, 1)
        
        image_array = image_array.reshape(1, 28, 28, 1)
        
        # 모델 로드 상태 확인
        if not model_ready:
            if model_loading:
                return jsonify({
                    'error': '데이터를 로드하는 중입니다. 잠시 후 다시 시도해주세요.',
                    'loading': True
                }), 503
            else:
                return jsonify({'error': '모델이 로드되지 않았습니다'}), 500
        
        if model is None:
            return jsonify({'error': '모델이 초기화되지 않았습니다'}), 500
        
        # QuickDrawClassifier인지 확인
        from model_loader import QuickDrawClassifier
        if isinstance(model, QuickDrawClassifier):
            # 데이터셋 기반 분류기 사용
            image_2d = image_array.reshape(28, 28)
            # 이미지가 실제로 그려진 부분이 있는지 확인
            if np.sum(image_2d) < 0.01:
                # 거의 비어있으면 균등 분포 반환
                predictions = np.ones(len(categories)) / len(categories)
            else:
                predictions = model.predict(image_2d)
        else:
            # TensorFlow 모델 사용
            predictions = model.predict(image_array, verbose=0)
            predictions = predictions[0]
        
        # 디버깅: 예측 결과 확인
        print(f"\n[DEBUG] 예측 결과 상위 5개:")
        top_indices = np.argsort(predictions)[-5:][::-1]
        for i, idx in enumerate(top_indices):
            print(f"  {i+1}. {categories[idx]}: {predictions[idx]:.4f}")
        
        results = []
        for idx in top_indices:
            results.append({
                'category': categories[idx],
                'confidence': float(predictions[idx])
            })
        
        return jsonify({
            'success': True,
            'predictions': results
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    print(f"\n{'='*50}")
    print(f"서버 시작 중...")
    print(f"브라우저에서 다음 주소로 접속하세요:")
    print(f"  http://localhost:{port}")
    print(f"  http://127.0.0.1:{port}")
    print(f"{'='*50}\n")
    
    # 백그라운드에서 모델 로드 시작
    init_model()
    
    try:
        app.run(debug=True, host='127.0.0.1', port=port, use_reloader=False)
    except OSError as e:
        if "Address already in use" in str(e):
            print(f"\n오류: 포트 {port}가 이미 사용 중입니다.")
            print("다른 포트를 사용하려면:")
            print(f"  PORT=5002 python app.py")
        else:
            raise

