# ============================================
# LINEAR REGRESSION HEALTH COSTS CALCULATOR
# ============================================

# 1. Import thư viện
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 2. Tải dữ liệu
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
data = pd.read_csv(url)
print("Kích thước dữ liệu:", data.shape)
print(data.head())

# 3. Chuyển dữ liệu phân loại thành số
data = pd.get_dummies(data, columns=['sex', 'smoker', 'region'], drop_first=True)

# 4. Chia tập train/test
train_dataset, test_dataset = train_test_split(data, test_size=0.2, random_state=42)
train_labels = train_dataset.pop('expenses')
test_labels = test_dataset.pop('expenses')

# 5. Chuẩn hóa dữ liệu
scaler = StandardScaler()
train_dataset = pd.DataFrame(scaler.fit_transform(train_dataset), columns=train_dataset.columns)
test_dataset = pd.DataFrame(scaler.transform(test_dataset), columns=test_dataset.columns)

# 6. Xây dựng mô hình Linear Regression mở rộng (hiệu suất cao hơn)
model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=[len(train_dataset.keys())]),
    layers.Dense(64, activation='relu'),
    layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.01),
    loss='mae',
    metrics=['mae']
)

# 7. Huấn luyện
history = model.fit(
    train_dataset, train_labels,
    validation_split=0.2,
    epochs=200,
    verbose=0
)

# 8. Đánh giá mô hình
loss, mae = model.evaluate(test_dataset, test_labels, verbose=0)
print(f"\nMean Absolute Error (MAE): ${mae:.2f}")

# 9. Vẽ biểu đồ huấn luyện
plt.figure(figsize=(8,4))
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Val MAE')
plt.xlabel('Epochs')
plt.ylabel('MAE')
plt.legend()
plt.title('Quá trình huấn luyện')
plt.show()

# 10. Dự đoán và vẽ kết quả
predictions = model.predict(test_dataset).flatten()

plt.figure(figsize=(6,6))
plt.scatter(test_labels, predictions, alpha=0.7)
plt.xlabel('Thực tế ($)')
plt.ylabel('Dự đoán ($)')
plt.title('So sánh chi phí y tế thực tế và dự đoán')
plt.plot([0, 60000], [0, 60000], 'r')
plt.show()

# 11. In vài kết quả mẫu
comparison = pd.DataFrame({'Thực tế': test_labels.values[:10], 'Dự đoán': predictions[:10]})
print("\nSo sánh 10 mẫu đầu tiên:")
print(comparison)
