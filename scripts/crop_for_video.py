"""Crop tall Streamlit screenshots (1520x3526) to 1664x928 for the video pipeline."""
from PIL import Image
from pathlib import Path

TARGET = (1664, 928)
BG = (14, 17, 23)  # Streamlit dark theme #0E1117

def crop_and_fit(src: str, dst: str, box: tuple[int, int, int, int]):
    """Crop source image to box, resize to fit TARGET, center on dark canvas."""
    img = Image.open(src).crop(box)
    img.thumbnail(TARGET, Image.LANCZOS)
    canvas = Image.new("RGB", TARGET, BG)
    x_off = (TARGET[0] - img.width) // 2
    y_off = (TARGET[1] - img.height) // 2
    canvas.paste(img, (x_off, y_off))
    canvas.save(dst)
    print(f"  {Path(dst).name}: cropped {box} -> {img.size} -> padded to {TARGET}")

base = "/Users/davidmontgomery/acoustic-momentum/demo_screenshots"
out  = "/Users/davidmontgomery/local-explainer-video/projects/bet365_cover_letter/images"
Path(out).mkdir(parents=True, exist_ok=True)

print("Cropping screenshots for video scenes...")

# Scene 3: Training results — Phase 3 section with metrics + momentum curve + charts
crop_and_fit(
    f"{base}/demo-02-training-complete.png",
    f"{out}/scene_003.png",
    (0, 480, 1520, 2400),
)

# Scene 5: Chelsea v Arsenal analysis — metrics row (4/4, 102s) + momentum curve
crop_and_fit(
    f"{base}/demo-05-analyze-results-chelsea-arsenal.png",
    f"{out}/scene_005.png",
    (0, 1280, 1520, 2600),
)

# Scene 6: Live replay — ALERT banner + Attack Pressure 0.723 + latency metrics
crop_and_fit(
    f"{base}/demo-07-live-replay-running.png",
    f"{out}/scene_006.png",
    (0, 2500, 1520, 3500),
)

print("Done. Inspect the 3 PNGs visually before proceeding.")
