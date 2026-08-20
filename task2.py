# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.optim as optim


X_tensor = torch.tensor([[100.0], [200.0], [300.0], [400.0]], dtype=torch.float32)
y_tensor = torch.tensor([[5.0], [10.0], [15.0], [20.0]], dtype=torch.float32)  # العلاقة y = 0.05x


class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.linear = nn.Linear(in_features=1, out_features=1)  # طبقة واحدة

    def forward(self, x):
        return self.linear(x)

model = SimpleNN()


criterion = nn.MSELoss()

optimizer = optim.SGD(model.parameters(), lr=0.00001)

for epoch in range(500):
    
    y_pred = model(X_tensor)

 
    loss = criterion(y_pred, y_tensor)

   
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# %% ===========================================


import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

data = {
    'Price': [15, 25, 30, 45, 12, 85, 90, 150],
    'Units_Sold': [120, 95, 80, 60, 150, 20, 15, 5],
    'Customer_Rating': [4.2, 4.5, 3.8, 4.0, 4.1, 4.8, 4.6, 4.9],
}
df = pd.DataFrame(data)
plt.figure(figsize=(10, 4))


plt.subplot(1, 2, 1)
sns.scatterplot(x=df['Price'], y=df['Units_Sold'], color='teal', s=100)
plt.title('Price vs Units Sold')

plt.subplot(1, 2, 2)
sns.heatmap(df.corr(), annot=True, cmap='Greens')
plt.title('Correlation Matrix Heatmap')
plt.tight_layout()
plt.show()
# %% ===========================================





import matplotlib.pyplot as plt
import numpy as np


study_hours = np.array([2, 4, 5, 7, 9])
score = np.array([55, 68, 75, 88, 96])

plt.figure(figsize=(8, 5))
plt.scatter(study_hours, score, color='green', marker='o', label='Students')
plt.plot(study_hours, score, color='orange', linestyle='--', label='Trend Line')

plt.title('Study Hours vs. Exam Score (Matplotlib Example)')
plt.xlabel('Study Hours (hrs)')
plt.ylabel('Exam Score (%)')
plt.legend()
plt.grid(True)
plt.show()
# %% ===========================================



import pandas as pd


data = {
    'Product': ['Laptop', 'Mouse', 'Keyboard', 'Monitor'],
    'Stock': [15, 50, 40, 20],
    'Price': [1200, 25, 45, 300]
}

df = pd.DataFrame(data)

print("--- 1. عرض أول صفين في الجدول ---")
print(df.head(2))

print("\n--- 2. عرض عمود المنتجات فقط ---")
print(df['Product'])

print("\n--- 3. المنتجات التي سعرها أكبر من 50 دولار ---")
filtered_df = df[df['Price'] > 50]
print(filtered_df)

df['Total_Value'] = df['Stock'] * df['Price']

print("\n--- 4. الجدول بعد إضافة القيمة الإجمالية للمخزون ---")
print(df)

print("\n--- 5. متوسط الأسعار ---")
print(df['Price'].mean())

