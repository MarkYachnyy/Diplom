import random

import numpy as np
from PIL import Image, ImageFilter
from PIL import ImageEnhance


def shakal_and_scale(image, rate, scale):
    orig_size = image.size

    # Шакалинг: уменьшаем разрешение, например, в 4 раза меньше
    small_size = (int(orig_size[0] / rate), int(orig_size[1] / rate))

    # Уменьшаем разрешение
    obj_lowres = image.resize(small_size, resample=Image.Resampling.LANCZOS)

    # Увеличиваем обратно до исходного размера
    return obj_lowres.resize((int(orig_size[0] * scale), int(orig_size[1] * scale)),
                             resample=Image.Resampling.BICUBIC)


def random_sample(image: Image, size) -> (Image, float):

    final_angle = 0

    angle_choice = random.choice([0, 90, 180, 270])
    if angle_choice == 90:
        image = image.transpose(Image.ROTATE_90)
        final_angle += 90
    elif angle_choice == 180:
        image = image.transpose(Image.ROTATE_180)
        final_angle += 180
    elif angle_choice == 270:
        final_angle += 270
        image = image.transpose(Image.ROTATE_270)

    w, h = image.size
    side_min = min(w, h)

    # случайный размер стороны квадрата
    scale = size
    crop_side = int(round(side_min * scale))

    # допустимые диапазоны для левого верхнего угла
    max_x = w - crop_side
    max_y = h - crop_side

    x0 = random.randint(0, max_x)
    y0 = random.randint(0, max_y)
    x1 = x0 + crop_side
    y1 = y0 + crop_side

    free_left = x0
    free_right = w - (x0 + crop_side)
    free_top = y0
    free_bottom = h - (y0 + crop_side)

    margin_x = min(free_left, free_right)
    margin_y = min(free_top, free_bottom)

    margin = min(margin_x, margin_y)

    if margin != 0:
        image = image.crop((x0 - margin, y0 - margin, x1 + margin, y1 + margin))
        rel = (margin + crop_side / 2) / (crop_side / np.sqrt(2))
        angl1 = np.arccos(rel) * 180 / np.pi if rel <= 1 else 0
        max_angle = int(45 - angl1)
        if max_angle != 0:
            angle = random.randint(-max_angle, max_angle + 1)
            image = image.rotate(angle, expand=False)
            final_angle += angle

    image = image.crop((margin, margin, margin + crop_side, margin + crop_side))

    return image, final_angle


def brightness(image, rate):
    brightness_enhancer = ImageEnhance.Brightness(image)
    return brightness_enhancer.enhance(rate)


def contrast(image, rate):
    contrast_enhancer = ImageEnhance.Contrast(image)
    return contrast_enhancer.enhance(rate)


def match_color_rgb_to_patch_soft(tank_rgb: Image,
                                  bg_rgb: Image,
                                  patch_box,
                                  blend_factor):  # не убивать контраст танка ниже 30% от фона
    """
    Смягчённый color matching с контролем силы и контраста.
    """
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

    preserve_std = bg_std

    eps = 1e-6
    tank_norm = (tank - tank_mean) / (tank_std + eps)
    tank_matched_full = tank_norm * preserve_std + bg_mean

    # ---- плавное смешивание ----
    tank_original = tank
    tank_matched = (blend_factor * tank_matched_full +
                    (1 - blend_factor) * tank_original)

    tank_matched = np.clip(tank_matched, 0, 255).astype(np.uint8)
    return Image.fromarray(tank_matched, mode="RGB")


def feather_edges_rgba(tank_rgba: Image, kernel_size):
    """Размытие альфы для естественных краёв"""
    r, g, b, a = tank_rgba.split()

    # альфу размываем (kernel_size = сила размытия краёв)
    a_feathered = a.filter(ImageFilter.GaussianBlur(radius=kernel_size))

    return Image.merge("RGBA", (r, g, b, a_feathered))


def add_noise(image, mean=0, sigma=10):
    """Добавление гауссовского шума к изображению PIL"""
    img_array = np.array(image).astype(np.int16)

    noise = np.random.normal(mean, sigma, img_array.shape).astype(np.int16)
    noisy_img = img_array + noise

    # Клипинг по диапазону допустимых значений (0-255)
    noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)

    return Image.fromarray(noisy_img)


def make_shadow(tank_rgba: Image.Image,
                blur_radius: int = 8,
                shadow_opacity: int = 120) -> Image.Image:
    # гарантируем RGBA
    tank = tank_rgba.convert("RGBA")
    w, h = tank.size

    # выделяем альфу как форму танка
    _, _, _, alpha = tank.split()

    # создаём холст под тень с паддингом
    pad = blur_radius * 2
    shadow_w = w + 2 * pad
    shadow_h = h + 2 * pad

    # чёрная картинка с прозрачностью 0
    shadow = Image.new("RGBA", (shadow_w, shadow_h), (0, 0, 0, 0))

    # альфа для тени: берём форму танка, но с нужной максимальной непрозрачностью
    # (масштабируем диапазон 0..255 -> 0..shadow_opacity)
    alpha_shadow = alpha.point(lambda a: a * shadow_opacity // 255)

    # вставляем чёрную «маску» в центр с паддингом
    # собственно тёмный силуэт (RGB=(0,0,0), A=alpha_shadow)
    silhouette = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    silhouette.putalpha(alpha_shadow)

    shadow.paste(silhouette, (pad, pad), mask=alpha_shadow)

    # размываем тень
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    return shadow


def add_grain_effect(image: Image.Image, sigma=20, opacity=0.3) -> Image.Image:
    """
    sigma: дисперсия шума в effect_noise (чем больше, тем контрастнее зерно)
    opacity: 0..1 — насколько сильно зерно видно.
    """
    img = image.convert("RGB")
    w, h = img.size

    # шумовая текстура (одноцветный Gaussian-noise)
    noise = Image.effect_noise((w, h), sigma)  # серое зерно [0..255]
    noise = noise.convert("RGB")

    # смешиваем режимом overlay/soft-light (здесь простая линейная интерполяция)
    return Image.blend(img, noise, opacity)


def get_brightness_lab(image: Image.Image, local_patch=None) -> float:

    if local_patch:
        img = image.crop(local_patch)
    else:
        img = image

    # RGB → LAB
    img_lab = img.convert("LAB")
    l_channel = np.asarray(img_lab.getchannel("L"))

    # средняя яркость L [0,100]
    brightness = l_channel.mean()
    return brightness / 100



