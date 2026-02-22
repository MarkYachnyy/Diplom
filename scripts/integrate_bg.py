import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def match_color_rgb_to_patch_soft(tank_rgb: Image.Image,
                                  bg_rgb: Image.Image,
                                  patch_box,
                                  blend_factor,  # 0.0=оригинал, 1.0=полный матчинг
                                  min_std_ratio):  # не убивать контраст танка ниже 30% от фона

    tank = np.asarray(tank_rgb.convert("RGB"), dtype=np.float32)
    bg = np.asarray(bg_rgb.convert("RGB"), dtype=np.float32)

    l, t, r, b = patch_box
    bg_patch = bg[t:b, l:r, :]

    tank_flat = tank.reshape(-1, 3)
    bg_flat = bg_patch.reshape(-1, 3)

    tank_mean = tank_flat.mean(axis=0)
    tank_std = tank_flat.std(axis=0)
    bg_mean = bg_flat.mean(axis=0)
    bg_std = bg_flat.std(axis=0)

    # ---- защита от потери контраста ----
    std_ratio = tank_std / (bg_std + 1e-6)
    preserve_std = bg_std #np.maximum(bg_std * min_std_ratio, tank_std)

    eps = 1e-6
    tank_norm = (tank - tank_mean) / (tank_std + eps)
    tank_matched_full = tank_norm * preserve_std + bg_mean

    # ---- плавное смешивание ----
    tank_original = tank
    tank_matched = (blend_factor * tank_matched_full +
                    (1 - blend_factor) * tank_original)

    tank_matched = np.clip(tank_matched, 0, 255).astype(np.uint8)
    return Image.fromarray(tank_matched, mode="RGB")


def place_tank_random(bg_path, tank_path, out_path, blend_factor=0.4, min_std_ratio=0.5):
    bg = Image.open(bg_path).convert("RGB")
    tank = Image.open(tank_path).convert("RGBA")

    obj = tank
    # Исходный размер объекта
    orig_size = obj.size


    # Шакалинг: уменьшаем разрешение, например, в 4 раза меньше
    scale_down_factor = 2
    small_size = (orig_size[0] // scale_down_factor, orig_size[1] // scale_down_factor)


    # Уменьшаем разрешение
    obj_lowres = obj.resize(small_size, resample=Image.BILINEAR)

    # Увеличиваем обратно до исходного размера
    tank = obj_lowres.resize((int(orig_size[0] * 0.7), int(orig_size[1] * 0.7)),
                             resample=Image.NEAREST)

    contrast_enhancer = ImageEnhance.Contrast(tank)
    tank = contrast_enhancer.enhance(0.5)

    bg_w, bg_h = bg.size

    # поворот + случайный масштаб
    angle = random.uniform(0, 360)
    tank_rot = tank.rotate(angle, expand=True, resample=Image.BICUBIC)

    tw, th = tank_rot.size
    scale = random.uniform(0.9, 1.1)  # случайный размер
    new_size = (int(tw * scale), int(th * scale))
    tank_rot = tank_rot.resize(new_size, resample=Image.BICUBIC)
    tw, th = tank_rot.size

    # случайное положение
    x = random.randint(0, bg_w - tw)
    y = random.randint(0, bg_h - th)

    # ---- мягкий color matching ----
    patch_box = (x, y, x + tw, y + th)
    tank_rgb, tank_a = tank_rot.split()[:3], tank_rot.split()[3]
    tank_rgb_img = Image.merge("RGB", tank_rgb)

    tank_rgb_matched = match_color_rgb_to_patch_soft(
        tank_rgb_img, bg, patch_box,
        blend_factor=blend_factor,  # 30-50% обычно идеально
        min_std_ratio=min_std_ratio  # сохраняем минимум 50% контраста танка
    )

    # собираем RGBA
    tank_matched_rgba = Image.merge("RGBA", (*tank_rgb_matched.split(), tank_a))
    tank_feathered = feather_edges_rgba(tank_matched_rgba, kernel_size=random.uniform(3.0, 3.1))

    # вставка
    bg_rgba = bg.convert("RGBA")
    bg_rgba.paste(tank_feathered, (x, y), mask=tank_matched_rgba)
    bg_final = bg_rgba.convert("RGB")
    bg_final.save(out_path, quality=95)

    return x, y, tw, th, angle


def feather_edges_rgba(tank_rgba: Image.Image, kernel_size):
    """Размытие альфы для естественных краёв"""
    r, g, b, a = tank_rgba.split()

    # альфу размываем (kernel_size = сила размытия краёв)
    a_feathered = a.filter(ImageFilter.GaussianBlur(radius=kernel_size))

    return Image.merge("RGBA", (r, g, b, a_feathered))



# использование
if __name__ == "__main__":
    bbox = place_tank_random(
        "../backgrounds/train/Screenshot_20251118_212224_Google Earth.jpg",
        "../objects/Picsart_25-11-23_22-46-50-439.png",
        "result_soft.jpg",
        blend_factor=random.uniform(0.3, 0.8),  # регулируй от 0.2 (слабый) до 0.6 (сильный)
        min_std_ratio=0.5  # танковый контраст не ниже 50% от фона
    )
    print("Параметры:", bbox)
