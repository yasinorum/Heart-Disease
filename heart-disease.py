import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score,
)

os.makedirs("grafikler", exist_ok=True)

# 1) Veriyi yükle
df = pd.read_csv("heart_disease.csv")  # indirdiğiniz dosyanın adını yazın
print(df.columns.tolist())              # sütun adlarını kontrol edin

# 2) Hedef sütun (Yes/No -> 1/0)
hedef_sutun = "Heart Disease Status"
y = df[hedef_sutun].map({"Yes": 1, "No": 0})
X = df.drop(columns=[hedef_sutun])

maske = y.notna()
X, y = X[maske], y[maske].astype(int)

# 3) Kategorik sütunlar
kategorik = X.select_dtypes(include="object").columns.tolist()

# 4) Parametreler (bir değişkende tutuluyor)
params = {
    "algoritma": "HistGradientBoostingClassifier",
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_depth": 4,
    "l2_regularization": 1.0,
    "class_weight": "balanced",
    "test_size": 0.2,
    "random_state": 42,
}

# 5) Train / test ayrımı
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=params["test_size"],
    random_state=params["random_state"],
    stratify=y,
)

# 6) Ön işleme + model
on_isleme = ColumnTransformer(
    [("kat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), kategorik)],
    remainder="passthrough",
)

model = Pipeline([
    ("on_isleme", on_isleme),
    ("clf", HistGradientBoostingClassifier(
        learning_rate=params["learning_rate"],
        max_iter=params["max_iter"],
        max_depth=params["max_depth"],
        l2_regularization=params["l2_regularization"],
        class_weight=params["class_weight"],
        random_state=params["random_state"],
    )),
])

# 7) Eğitim ve tahmin
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# 8) Metrikler bir değişkende
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1_score": f1_score(y_test, y_pred, zero_division=0),
}
auc = roc_auc_score(y_test, y_proba)

print("Parametreler:", params)
print("Metrikler:")
for ad, deger in metrics.items():
    print(f"  {ad}: {deger:.4f}")
print(f"  roc_auc: {auc:.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 9) Grafikler (2x2 özet)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 9a) Sınıf dağılımı
sayilar = y.value_counts().sort_index()
axes[0, 0].bar(["Hastalık yok (0)", "Hastalık var (1)"], sayilar.values,
               color=["#4C9F70", "#D9534F"])
for i, v in enumerate(sayilar.values):
    axes[0, 0].text(i, v, str(v), ha="center", va="bottom")
axes[0, 0].set_title("Sınıf Dağılımı")
axes[0, 0].set_ylabel("Örnek sayısı")

# 9b) Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Yok", "Var"], cmap="Blues", ax=axes[0, 1], colorbar=False
)
axes[0, 1].set_title("Confusion Matrix")

# 9c) ROC eğrisi
RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1, 0], name=f"AUC = {auc:.3f}")
axes[1, 0].plot([0, 1], [0, 1], "k--", label="Rastgele")
axes[1, 0].set_title("ROC Eğrisi")
axes[1, 0].legend(loc="lower right")

# 9d) Metrik çubuk grafiği
adlar = ["Accuracy", "Precision", "Recall", "F1"]
degerler = list(metrics.values())
cubuklar = axes[1, 1].bar(adlar, degerler, color=["#5B8DEF", "#F0AD4E", "#D9534F", "#4C9F70"])
for c, v in zip(cubuklar, degerler):
    axes[1, 1].text(c.get_x() + c.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom")
axes[1, 1].set_ylim(0, 1.05)
axes[1, 1].set_title("Performans Metrikleri")

plt.tight_layout()
plt.savefig("grafikler/ozet.png", dpi=150)
plt.show()

# 10) Özellik önemi (permutation importance, orijinal sütun adlarıyla)
sonuc = permutation_importance(
    model, X_test, y_test, scoring="f1", n_repeats=10,
    random_state=params["random_state"],
)
onem = pd.Series(sonuc.importances_mean, index=X_test.columns).sort_values()

plt.figure(figsize=(8, 7))
onem.plot(kind="barh", color="#5B8DEF")
plt.title("Özellik Önemi (Permutation Importance, F1)")
plt.xlabel("F1 skorundaki ortalama düşüş")
plt.tight_layout()
plt.savefig("grafikler/ozellik_onemi.png", dpi=150)
plt.show()