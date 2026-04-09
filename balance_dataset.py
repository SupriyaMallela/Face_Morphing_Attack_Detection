import os
import shutil
import random

real_folder = "dataset/real"
morph_folder = "dataset/morph"

real_images = os.listdir(real_folder)
morph_images = os.listdir(morph_folder)

target = len(morph_images)  # match morph count
count = len(real_images)

print("Real images:", count)
print("Morph images:", target)

while count < target:
    img = random.choice(real_images)

    src = os.path.join(real_folder, img)
    new_name = f"copy_{count}_{img}"
    dst = os.path.join(real_folder, new_name)

    shutil.copy(src, dst)
    count += 1

print("Balanced REAL images:", count)
print("MORPH images:", target)