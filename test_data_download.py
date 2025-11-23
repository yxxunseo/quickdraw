"""
데이터 다운로드 테스트 스크립트
"""
from download_quickdraw_data import load_quickdraw_dataset
from model_loader import load_categories

if __name__ == '__main__':
    categories = load_categories()
    print(f"총 {len(categories)}개 카테고리")
    
    # 처음 5개만 테스트
    test_categories = categories[:5]
    print(f"\n테스트 카테고리: {test_categories}")
    
    dataset = load_quickdraw_dataset(test_categories, max_samples_per_category=100)
    
    print(f"\n다운로드 결과:")
    print(f"  - 성공한 카테고리: {len(dataset)}개")
    for cat, data in dataset.items():
        print(f"    {cat}: {len(data)}개 샘플")

