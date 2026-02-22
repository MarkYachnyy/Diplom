from ultralytics import YOLO
import yaml
from pathlib import Path

if __name__ == '__main__':

    # 1. Загрузка предобученной nano-модели
    model = YOLO('../runs/train/yolov8n_custom/weights/last.pt')

    # 2. Обучение модели
    results = model.train(
        resume=True,
        data='satellite_tanks.yaml',      # путь к YAML файлу с описанием датасета
        epochs=100,                  # количество эпох обучения
        imgsz=640,                   # размер входного изображения
        batch=16,                    # размер батча (уменьшите при нехватке VRAM)
        device=0,                    # GPU 0 (или 'cpu' для процессора)
        workers=0,                   # количество потоков для загрузки данных
        project='runs/train',        # папка для сохранения результатов
        name='yolov8n_custom',       # имя эксперимента
        save=True,                   # сохранять чекпоинты
        save_period=10,              # сохранять каждые 10 эпох
        patience=20,                 # early stopping если нет улучшений 20 эпох
        lr0=0.01,                    # начальная скорость обучения
        optimizer='AdamW',           # оптимизатор
        verbose=True                 # подробный вывод
    )

    # 3. Валидация обученной модели
    metrics = model.val()

    # 4. Сохранение финальной модели
    model.save('yolov8n_my_dataset.pt')  # сохраняем лучшую модель
