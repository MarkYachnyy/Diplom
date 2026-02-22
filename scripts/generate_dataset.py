import math
import os
import random
from copy import copy
from uuid import uuid4

from PIL import Image, ImageFilter

import transforms


def compose_images(backgrounds_folder, objects_folder, images_folder, labels_folder,
                   variations):
    has_object = objects_folder is not None
    # Список файлов фонов и объектов с поддержкой изображений
    background_files = [f for f in os.listdir(backgrounds_folder) if f.lower().endswith(('png', 'jpg', 'jpeg'))]
    if has_object:
        object_files = [f for f in os.listdir(objects_folder) if f.lower().endswith(('png', 'jpg', 'jpeg'))]
        objects = [Image.open(os.path.join(objects_folder, obj_name)).convert('RGBA') for obj_name in
                   object_files] if has_object else None

    index = 0
    total_volume = len(background_files) * (len(object_files) if has_object else 1) * variations
    step = 0.01
    porog = step

    backgrounds = [Image.open(os.path.join(backgrounds_folder, bg_name)).convert('RGBA') for bg_name in
                   background_files]

    for i in range(len(backgrounds)):
        bg_name = background_files[i]
        for j in range(len(objects) if has_object else 1):
            for v in range(variations):

                background = copy(backgrounds[i])
                index += 1
                uuid_name = uuid4()

                bg_scale = random.uniform(0.6, 0.8)
                background, bg_turn_angle = transforms.random_sample(background, bg_scale)
                background = transforms.brightness(background, random.uniform(0.95, 1.2))
                background = transforms.contrast(background, random.uniform(0.9, 1))
                bg_brightness = transforms.get_brightness_lab(background)

                if has_object:
                    obj = copy(objects[j])
                    obj_scale_choice = random.random()
                    if obj_scale_choice < 0.1:
                        obj_scale = random.uniform(0.9, 1)
                    else:
                        obj_scale = random.uniform(1.2, 1.6)

                    obj_min_side = min(obj.width, obj.height) * obj_scale

                    # Случайный поворот
                    angle = random.uniform(0, 360)
                    obj = obj.rotate(angle, expand=True)
                    obj_brightness = transforms.get_brightness_lab(obj)

                    # Случайное положение объекта, так чтобы он помещался целиком на фоне
                    max_x = max(background.width - obj.width, 0)
                    max_y = max(background.height - obj.height, 0)
                    x = random.randint(0, max_x)
                    y = random.randint(0, max_y)

                    obj = transforms.shakal_and_scale(obj, random.uniform(2, 2.5) / bg_scale, obj_scale * bg_scale)
                    obj = transforms.contrast(obj, random.uniform(0.4, 0.6))
                    brightness_ratio = min(0.8, bg_brightness) / obj_brightness
                    obj = transforms.brightness(obj, brightness_ratio * random.uniform(0.95, 1.05))

                    obj_rgb, obj_a = obj.split()[:3], obj.split()[3]
                    obj_rgb_img = Image.merge("RGB", obj_rgb)
                    obj_matched = transforms.match_color_rgb_to_patch_soft(obj_rgb_img, background,
                                                                           (x, y, x + obj.width, y + obj.height),
                                                                           random.uniform(0.3, 0.4))
                    obj = Image.merge("RGBA", (*obj_matched.split(), obj_a))
                    # obj = transforms.feather_edges_rgba(obj, random.uniform(1, 2))

                    # Вставляем объект с альфа-каналом
                    shadow_blur_radius = 2
                    shadow_opacity = 200 if bg_brightness > 0.7 else 100 if bg_brightness > 0.4 else 30
                    shadow = transforms.make_shadow(obj, blur_radius=shadow_blur_radius, shadow_opacity=shadow_opacity)
                    shadow_max_offset = obj_min_side // 3
                    shadow_offset_r = random.randint(shadow_max_offset // 2, shadow_max_offset)
                    shadow_offset_x = int(shadow_offset_r * math.sin(bg_turn_angle / 180 * math.pi))
                    shadow_offset_y = int(shadow_offset_r * math.cos(bg_turn_angle / 180 * math.pi))


                    background.paste(shadow,
                                     (x - shadow_blur_radius + shadow_offset_x,
                                      y - shadow_blur_radius + shadow_offset_y),
                                     shadow)

                    background.paste(obj, (x, y), obj)

                background = background.filter(ImageFilter.GaussianBlur(radius=random.uniform(1, 1.5)))

                background_no_alpha = background.convert('RGB')

                output_folder = images_folder
                labels_folder = labels_folder

                noisy_background = transforms.add_noise(background_no_alpha, sigma=random.uniform(0, 10))

                # Сохраняем в формате соотв. фона, конвертация RGB если JPEG
                ext = bg_name.split('.')[-1]
                out_file = os.path.join(output_folder, f"{uuid_name}.{ext}")
                if ext.lower() in ('jpg', 'jpeg'):
                    noisy_background = noisy_background.convert('RGB')
                noisy_background.save(out_file)

                label_str = ""

                if has_object:
                    # Метка
                    x_center = (x + obj.width / 2) / background.width
                    y_center = (y + obj.height / 2) / background.height
                    width_rel = obj.width / background.width
                    height_rel = obj.height / background.height

                    label_str = f"0 {x_center:.6f} {y_center:.6f} {width_rel:.6f} {height_rel:.6f}\n"

                label_filename = os.path.join(labels_folder, f"{uuid_name}.txt")
                with open(label_filename, 'w') as f:
                    f.write(label_str)

                if index / total_volume >= porog - 0.00001:
                    print(f'done {int(index / total_volume * 100)}%')
                    porog += step


# Пример вызова функции
compose_images(backgrounds_folder='../backgrounds_2/train', objects_folder="../objects_2",
               images_folder="../datasets/satellite_tanks_2/images/train",
               labels_folder="../datasets/satellite_tanks_2/labels/train",
               variations=1)
compose_images(backgrounds_folder='../backgrounds_2/val', objects_folder="../objects_2",
               images_folder="../datasets/satellite_tanks_2/images/val",
               labels_folder="../datasets/satellite_tanks_2/labels/val",
               variations=1)
