from ultralytics import YOLO
import yaml
from pathlib import Path


def create_yaml():
    """Создает YAML конфигурацию"""
    DATA_ROOT = Path(r"datasets/satellite_tanks_2")
    config = {
        'train': str(DATA_ROOT / "images/train"),
        'val': str(DATA_ROOT / "images/val"),
        'nc': 1,
        'names': ['tank']
    }

    yaml_file = Path("../satellite_tanks.yaml")
    with open(yaml_file, 'w') as f:
        yaml.dump(config, f)
    return str(yaml_file)


if __name__ == '__main__':
    # Ваши пути
    yaml_path = create_yaml()

    print(f"✅ Создан временный YAML: {yaml_path}")
    # 1. Загрузка предобученной nano-модели
    model = YOLO('yolo11n.pt')  # nano версия - самая легкая

    # 2. Обучение модели
    results = model.train(
        data=str(yaml_path),      # путь к YAML файлу с описанием датасета
        epochs=30,                  # количество эпох обучения
        imgsz=640,                   # размер входного изображения
        batch=32,                    # размер батча (уменьшите при нехватке VRAM)
        device=0,                    # GPU 0 (или 'cpu' для процессора)
        workers=0,                   # количество потоков для загрузки данных
        project='../runs/train',        # папка для сохранения результатов
        name='yolo11n_custom',       # имя эксперимента
        save=True,                   # сохранять чекпоинты
        save_period=3,              # сохранять каждые 10 эпох
        patience=8,                 # early stopping если нет улучшений 20 эпох
        lr0=0.01,                    # начальная скорость обучения
        optimizer='AdamW',           # оптимизатор
        verbose=True                  # подробный вывод
    )

    # 3. Валидация обученной модели
    metrics = model.val()

    # 4. Сохранение финальной модели
    model.save('yolo11n_my_dataset.pt')  # сохраняем лучшую модель
