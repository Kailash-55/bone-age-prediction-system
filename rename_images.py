import os

image_folder = r"C:\kailash\Bone age prediction\images"

for filename in os.listdir(image_folder):
    if filename.startswith("BoneAge_test_") and filename.endswith(".png"):
        new_name = filename.replace("test", "train")
        old_path = os.path.join(image_folder, filename)
        new_path = os.path.join(image_folder, new_name)
        if not os.path.exists(new_path):
            os.rename(old_path, new_path)
        else:
            print(f"⚠️ Skipping {new_name}, already exists")
print("✅ Renaming complete")
