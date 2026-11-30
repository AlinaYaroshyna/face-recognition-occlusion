import matplotlib.pyplot as plt
import numpy as np

# --- 1. ДАННЫЕ ЭКСПЕРИМЕНТА ---
detectors = ['RetinaFace', 'MTCNN', 'YOLOv8']
models = ['ArcFace', 'Facenet512', 'VGG-Face']

# Данные сходства (Similarity %) из вашей таблицы
# [ArcFace, Facenet512, VGG-Face]
data = {
    'RetinaFace': [79.27, 78.44, 64.52],
    'MTCNN': [75.16, 70.08, 47.35],
    'YOLOv8': [99.12, 78.44, 0.00],  # VGG-Face для YOLO не прогонялся (0 = N/A)
}

# Порог распознавания (стандартный для косинусного сходства)
THRESHOLD = 50.0

# --- 2. НАСТРОЙКА СТИЛЯ И ГРАФИКА ---
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

x = np.arange(len(models))  # Позиции групп (моделей)
width = 0.25  # Ширина столбцов

# Академическая палитра цветов
colors = {
    'RetinaFace': '#2b5c8f',  # Тёмно-синий
    'MTCNN': '#d95f02',       # Оранжево-терракотовый
    'YOLOv8': '#2ca02c'       # Зеленый (акцент на лучшем результате)
}

# --- 3. ПОСТРОЕНИЕ СТОЛБЦОВ ---
rects1 = ax.bar(x - width, data['RetinaFace'], width, label='RetinaFace', color=colors['RetinaFace'], edgecolor='black', linewidth=0.8)
rects2 = ax.bar(x, data['MTCNN'], width, label='MTCNN', color=colors['MTCNN'], edgecolor='black', linewidth=0.8)
rects3 = ax.bar(x + width, data['YOLOv8'], width, label='YOLOv8', color=colors['YOLOv8'], edgecolor='black', linewidth=0.8)

# Линия порога принятия решения (Threshold)
ax.axhline(y=THRESHOLD, color='red', linestyle='--', linewidth=1.5, label=f'Decision Threshold ({THRESHOLD:.0f}%)')

# --- 4. ПОДПИСИ ЗНАЧЕНИЙ НАД СТОЛБЦАМИ ---
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        if height > 0:
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # Смещение вверх на 3pt
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

# --- 5. ОФОРМЛЕНИЕ ОСЕЙ И ЗАГОЛОВКОВ (НА ПОЛЬСКОМ ЯЗЫКЕ ДЛЯ ДИПЛОМА) ---
ax.set_ylabel('Podobieństwo biometryczne [%]', fontsize=12, fontweight='bold')
ax.set_title('Porównanie skuteczności detektorów i modeli rozpoznawania (Test w okularach)', fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11, fontweight='bold')
ax.set_ylim(0, 110)

# Легенда
ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9, fontsize=10)

# Подсветка лучшего результата (YOLOv8 + ArcFace)
ax.annotate('Najwyższa skuteczność\n(99.12%)',
            xy=(0 + width, 99.12),
            xytext=(0.55, 102),
            fontsize=9, fontweight='bold', ha='center')

plt.tight_layout()

# --- 6. СОХРАНЕНИЕ В ВЫСОКОМ РАЗРЕШЕНИИ ---
output_filename = "detector_model_comparison.png"
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"[INFO] График успешно сохранен в файл: {output_filename}")

# Отобразить диаграмму
plt.show()