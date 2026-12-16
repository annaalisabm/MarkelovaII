
# Лабораторная работа №2. Вариант 18
# y = tan(x1) / (3 + exp(-2*x2))


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # для 3D


# Шаг 1. Генерация данных

N = 500

# Для tan(x1) диапазон выбран внутри (-π/2, π/2), чтобы не было разрывов
x1 = np.linspace(-1.4, 1.4, N)
x2 = np.linspace(-3.0, 3.0, N)

# Сетка для 3D-графика (пригодится в шаге 5)
X1, X2 = np.meshgrid(x1, x2)


def compute_y(x1, x2):
    """y = tan(x1) / (3 + exp(-2*x2))"""
    return np.tan(x1) / (3 + np.exp(-2 * x2))


y = compute_y(x1, x2)

# Создаём DataFrame и сохраняем в CSV
data = pd.DataFrame({
    'x1': x1,
    'x2': x2,
    'y':  y
})
data.to_csv('data.csv', index=False)

print("Файл data.csv создан. Размер:", data.shape)
print(data.head())


# Шаг 2. Графики y(x1) и y(x2)

data = pd.read_csv('data.csv')

# --- y(x1), при x2 = константа (среднее) ---
x2_const = data['x2'].mean()
mask_x2 = np.isclose(data['x2'], x2_const, atol=0.1)
sub1 = data[mask_x2].sort_values('x1')

plt.figure(figsize=(9, 5))
plt.plot(sub1['x1'], sub1['y'], color='blue', linewidth=1.5, label='y(x1)')
plt.scatter(sub1['x1'], sub1['y'], color='red', s=15, label='точки')
plt.title(f'y(x1) при x2 ≈ {x2_const:.2f} (вариант 18)')
plt.xlabel('x1')
plt.ylabel('y')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# --- y(x2), при x1 = константа (среднее) ---
x1_const = data['x1'].mean()
mask_x1 = np.isclose(data['x1'], x1_const, atol=0.1)
sub2 = data[mask_x1].sort_values('x2')

plt.figure(figsize=(9, 5))
plt.plot(sub2['x2'], sub2['y'], color='green', linewidth=1.5, label='y(x2)')
plt.scatter(sub2['x2'], sub2['y'], color='orange', s=15, label='точки')
plt.title(f'y(x2) при x1 ≈ {x1_const:.2f} (вариант 18)')
plt.xlabel('x2')
plt.ylabel('y')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()



# Шаг 3. Статистика: mean, min, max

print("\n" + "=" * 60)
print("Статистика по столбцам")
print("=" * 60)
stats = pd.DataFrame({
    'mean': data.mean(),
    'min':  data.min(),
    'max':  data.max()
})
print(stats)

# Шаг 4. Фильтрация и сохранение
# Условие: x1 < mean(x1)  ИЛИ  x2 < mean(x2
mean_x1 = data['x1'].mean()
mean_x2 = data['x2'].mean()

filtered = data[(data['x1'] < mean_x1) | (data['x2'] < mean_x2)]
filtered.to_csv('filtered_data.csv', index=False)

print("\n" + "=" * 60)
print("Фильтрация")
print("=" * 60)
print(f"mean(x1) = {mean_x1:.4f}")
print(f"mean(x2) = {mean_x2:.4f}")
print(f"Исходных строк:  {len(data)}")
print(f"Отфильтровано:   {len(filtered)}")
print("Сохранено в filtered_data.csv")


# Шаг 5. 3D-график y(x1, x2) в отдельном окне

Y3D = compute_y(X1, X2)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X1, X2, Y3D,
                       cmap='viridis',
                       edgecolor='none',
                       alpha=0.9)

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
ax.set_title('3D: y = tan(x1) / (3 + exp(-2*x2)), вариант 18')

fig.colorbar(surf, shrink=0.5, aspect=10, label='y')
plt.tight_layout()
plt.show(block=True)