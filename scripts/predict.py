from ultralytics import YOLO

model = YOLO('../MODELS_ARCHIVE/08022026.pt')

results = model.predict('../test_images/set1/images/test', conf=0.25, iou=0.45)

for r in results:
    r.show()  # показать изображение с боксами

# metrics = model.val(
#     augment=False,
#     data="set1.yaml",      # указывает на test
#     split="predict",          # явно test (не val)
#     conf=0.05,             # твой порог
#     iou=0.5,               # NMS IoU
#     plots=True,            # график PR‑кривой
#     workers=0
# )
