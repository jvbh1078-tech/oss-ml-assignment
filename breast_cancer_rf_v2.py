# breast_cancer_rf_v2.py
# Breast Cancer 데이터셋을 이용한 Random Forest 분류 모델 - 개선 버전
# Commit 2: 파라미터 튜닝, 상세 평가 지표(classification_report, confusion_matrix),
#           Feature Importance 분석 추가

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import numpy as np

# 1. 데이터셋 로드
data = load_breast_cancer()
X = data.data
y = data.target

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

# 3. 파라미터 비교 실험
print("\n=== 파라미터 실험 ===")
experiments = [
    {"n_estimators": 100, "max_depth": None},
    {"n_estimators": 200, "max_depth": 10},
    {"n_estimators": 200, "max_depth": 5},
]
for params in experiments:
    clf_exp = RandomForestClassifier(random_state=42, **params)
    clf_exp.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf_exp.predict(X_test))
    print(f"  n_estimators={params['n_estimators']:3d}, "
          f"max_depth={str(params['max_depth']):4s}  =>  Accuracy: {acc:.4f}")

# 4. 최종 모델 학습 (최적 파라미터 선택: n_estimators=200, max_depth=10)
print("\n=== 최종 모델 (n_estimators=200, max_depth=10) ===")
clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# 5. 정확도 출력
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")

# 6. 상세 평가 지표
print("\n[Classification Report]")
print(classification_report(y_test, y_pred, target_names=data.target_names))

print("[Confusion Matrix]")
cm = confusion_matrix(y_test, y_pred)
print(f"              예측 malignant  예측 benign")
print(f"실제 malignant      {cm[0][0]:5d}        {cm[0][1]:5d}")
print(f"실제 benign         {cm[1][0]:5d}        {cm[1][1]:5d}")

# 7. Feature Importance 상위 5개
print("\n[Feature Importance Top 5]")
fi = clf.feature_importances_
top5_idx = np.argsort(fi)[::-1][:5]
for rank, idx in enumerate(top5_idx, 1):
    print(f"  {rank}. {data.feature_names[idx]:<30s}: {fi[idx]:.4f}")
