import os
import urllib.request
import shutil

test_dir = "perception/test_images"
os.makedirs(test_dir, exist_ok=True)

# 1. Copy the Gazebo tb3_sandbox sim screenshot
gz_src = "C:/Users/adity/.gemini/antigravity-ide/brain/8adb7592-4310-4a47-999f-45dd84fdb1ff/phase0_nav2_map_evidence.png"
gz_dst = os.path.join(test_dir, "gazebo_sandbox.png")
if os.path.exists(gz_src):
    shutil.copy(gz_src, gz_dst)
    print(f"Copied Gazebo sandbox sim image to {gz_dst}")

# 2. Download sample office scene (contains chairs, desks, monitors)
url_office = "https://images.unsplash.com/photo-1524758631624-e2822e304c36?w=800&auto=format&fit=crop"
dst_office = os.path.join(test_dir, "office_room.jpg")
urllib.request.urlretrieve(url_office, dst_office)
print(f"Downloaded office test image to {dst_office}")

# 3. Download sample living room scene (contains sofa, coffee table, lamp)
url_living = "https://images.unsplash.com/photo-1555041469-a586c61ea9bc?w=800&auto=format&fit=crop"
dst_living = os.path.join(test_dir, "living_room.jpg")
urllib.request.urlretrieve(url_living, dst_living)
print(f"Downloaded living room test image to {dst_living}")
