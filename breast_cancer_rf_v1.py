# breast_cancer_rf_v1.py
# Breast Cancer 데이터셋을 이용한 Random Forest 분류 모델 - 초기 버전
# Commit 1: 데이터 로드, train/test split, 기본 모델 학습 및 정확도 출력

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. 데이터셋 로드
data = load_breast_cancer()
X = data.data    # 특성 행렬 (569 x 30)
y = data.target  # 레이블 (0: malignant, 1: benign)

print("=== Breast Cancer Dataset ===")
print(f"전체 샘플 수   : {X.shape[0]}")
print(f"특성 수        : {X.shape[1]}")
print(f"클래스         : {list(data.target_names)}")
print(f"클래스 분포    : malignant={sum(y==0)}, benign={sum(y==1)}")

# 2. train / test split (8:2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n훈련 데이터 : {X_train.shape[0]}개")
print(f"테스트 데이터: {X_test.shape[0]}개")

# 3. Random Forest 모델 학습 (기본 파라미터)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# 4. 예측 및 정확도 출력
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n=== 모델 학습 결과 ===")
print(f"모델      : RandomForestClassifier")
print(f"n_estimators : 100")
print(f"Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
