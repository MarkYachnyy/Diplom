import os


def clear_folder(folder_path):
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)


folders = ["../datasets/satellite_tanks_2/images/train",
               "../datasets/satellite_tanks_2/images/val",
               "../datasets/satellite_tanks_2/labels/train",
               "../datasets/satellite_tanks_2/labels/val"]

for folder in folders:
    clear_folder(folder)