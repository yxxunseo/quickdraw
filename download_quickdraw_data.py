"""
QuickDraw numpy bitmap 데이터 다운로드 및 로드
학습 없이 데이터셋을 직접 활용합니다.
"""
import os
import numpy as np
import urllib.request
import urllib.parse
import ssl

# SSL 인증서 검증 우회 (macOS에서 자주 발생하는 문제)
ssl_context = ssl.create_default_context()
ssl_context.check_hostname = False
ssl_context.verify_mode = ssl.CERT_NONE

try:
    from tqdm import tqdm
except ImportError:
    # tqdm이 없으면 그냥 리스트 사용
    def tqdm(iterable, **kwargs):
        return iterable

def download_category_data(category, max_samples=1000):
    """
    특정 카테고리의 numpy bitmap 데이터 다운로드
    """
    # URL 인코딩 (공백 등을 처리)
    category_encoded = urllib.parse.quote(category, safe='')
    url = f"https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{category_encoded}.npy"
    filepath = f"data/{category}.npy"
    
    try:
        # 다운로드
        print(f"다운로드 중: {category}")
        # SSL 컨텍스트를 사용한 요청
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, context=ssl_context) as response:
            with open(filepath, 'wb') as out_file:
                out_file.write(response.read())
        
        # 데이터 로드
        data = np.load(filepath)
        
        # 샘플 수 제한
        if len(data) > max_samples:
            data = data[:max_samples]
        
        print(f"  ✓ {category}: {len(data)}개 샘플 로드됨")
        return data
    except Exception as e:
        print(f"  ✗ {category} 다운로드 실패: {e}")
        # 파일이 있으면 삭제
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except:
                pass
        return None

def load_quickdraw_dataset(categories, max_samples_per_category=1000):
    """
    QuickDraw 데이터셋 로드
    """
    os.makedirs('data', exist_ok=True)
    
    dataset = {}
    
    print(f"QuickDraw 데이터셋 로드 중... (카테고리당 최대 {max_samples_per_category}개 샘플)")
    print(f"총 {len(categories)}개 카테고리 처리 예정\n")
    
    success_count = 0
    fail_count = 0
    
    for idx, category in enumerate(tqdm(categories, desc="다운로드 진행")):
        # 이미 다운로드된 파일이 있으면 로드
        filepath = f"data/{category}.npy"
        if os.path.exists(filepath):
            try:
                data = np.load(filepath)
                if len(data) == 0:
                    # 빈 파일이면 다시 다운로드
                    print(f"  경고: {category} 파일이 비어있습니다. 다시 다운로드합니다.")
                    os.remove(filepath)
                    data = download_category_data(category, max_samples_per_category)
                else:
                    if len(data) > max_samples_per_category:
                        data = data[:max_samples_per_category]
                    dataset[category] = data
                    success_count += 1
            except Exception as e:
                # 파일이 손상되었으면 다시 다운로드
                print(f"  경고: {category} 파일 로드 실패 ({e}). 다시 다운로드합니다.")
                try:
                    os.remove(filepath)
                except:
                    pass
                data = download_category_data(category, max_samples_per_category)
                if data is not None and len(data) > 0:
                    dataset[category] = data
                    success_count += 1
                else:
                    fail_count += 1
        else:
            # 다운로드
            data = download_category_data(category, max_samples_per_category)
            if data is not None and len(data) > 0:
                dataset[category] = data
                success_count += 1
            else:
                fail_count += 1
    
    print(f"\n{'='*50}")
    print(f"로드 완료: 성공 {success_count}개, 실패 {fail_count}개")
    print(f"총 {len(dataset)}개 카테고리 데이터 준비됨")
    print(f"{'='*50}\n")
    
    return dataset

