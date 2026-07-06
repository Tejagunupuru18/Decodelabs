# ============================================================
#   Image Text Recognition using OCR
#   Libraries : OpenCV + EasyOCR  (no Tesseract needed!)
#   Python    : 3.12+
# ============================================================

import cv2                          # OpenCV – image reading and processing
import easyocr                     # EasyOCR – deep-learning based text recognition
import sys                         # for clean program exit on errors
import os                          # for file path checks
from PIL import Image              # Pillow – used as fallback image display


# ────────────────────────────────────────────────────────────
# FUNCTION 1 – Load image from disk
# ────────────────────────────────────────────────────────────
def load_image(image_path):
    """
    Loads an image from the given file path.
    Exits with a helpful message if the file is not found.
    """
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: '{image_path}'")
        print("        Place a valid image in the OCR_Project folder and try again.")
        sys.exit(1)

    # cv2.imread() reads the image into a NumPy array (BGR colour format)
    image = cv2.imread(image_path)

    if image is None:
        print(f"[ERROR] Could not read '{image_path}'. The file may be corrupt.")
        sys.exit(1)

    print(f"[INFO] Image loaded: {image_path}  |  Size: {image.shape[1]}x{image.shape[0]} px")
    return image


# ────────────────────────────────────────────────────────────
# FUNCTION 2 – Pre-process image for better OCR accuracy
# ────────────────────────────────────────────────────────────
def preprocess_image(image):
    """
    Applies a 3-step pipeline to improve text clarity:
      1. Grayscale          – removes colour noise
      2. Gaussian Blur      – smooths minor imperfections
      3. Adaptive Threshold – creates a crisp black-and-white image
    Returns the processed image.
    """
    # Step 1: Convert colour image (BGR) → grayscale (single channel)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 2: Gaussian Blur with a 5x5 kernel to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 3: Adaptive Thresholding – handles uneven lighting well
    processed = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    print("[INFO] Pre-processing complete (grayscale → blur → threshold).")
    return processed


# ────────────────────────────────────────────────────────────
# FUNCTION 3 – Extract text using EasyOCR
# ────────────────────────────────────────────────────────────
def extract_text(image_path):
    """
    Uses EasyOCR to detect and read text from the image file.

    EasyOCR returns a list of results, each containing:
      [bounding_box, detected_text, confidence_score]

    We join all detected text pieces into one string.
    """
    print("[INFO] Loading EasyOCR model (first run downloads ~100 MB, be patient)…")

    # Create a Reader object – 'en' means English language
    # gpu=False means it runs on CPU (works on all machines)
    reader = easyocr.Reader(['en'], gpu=False)

    # readtext() detects and reads all text from the image
    results = reader.readtext(image_path)

    if not results:
        print("[WARNING] No text detected in the image.")
        print("          Try a clearer image with larger, high-contrast text.")
        return None

    # Build the final text string from all detected segments
    lines = []
    print("\n── Detailed OCR Results ──────────────────────────────")
    print(f"  {'#':<4} {'Text':<35} {'Confidence'}")
    print("  " + "-" * 50)

    for i, (bbox, text, confidence) in enumerate(results, start=1):
        lines.append(text)
        # Print each detected segment with its confidence score
        print(f"  {i:<4} {text:<35} {confidence * 100:.1f} %")

    full_text = "\n".join(lines)
    print(f"\n[INFO] Extraction complete — {len(results)} text segment(s) found.")
    return full_text


# ────────────────────────────────────────────────────────────
# FUNCTION 4 – Save extracted text to output.txt
# ────────────────────────────────────────────────────────────
def save_text(text, output_path="output.txt"):
    """Writes the extracted text to a plain text file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[INFO] Extracted text saved → {output_path}")


# ────────────────────────────────────────────────────────────
# FUNCTION 5 – Display original and processed images
# ────────────────────────────────────────────────────────────
def show_images(original, processed):
    """
    Tries to show images with OpenCV first.
    Falls back to Pillow if OpenCV GUI is not available.
    """
    try:
        # Test if OpenCV can open a window on this system
        cv2.namedWindow("Test", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("Test")

        # OpenCV works — show both images
        cv2.imshow("Original Image", original)
        cv2.imshow("Processed Image (OCR input)", processed)
        print("[INFO] Showing images — press any key in the image window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except cv2.error:
        # OpenCV GUI not available — use Pillow instead
        print("[INFO] OpenCV display not available. Opening images with Pillow viewer…")

        # Convert OpenCV BGR image → RGB for Pillow
        original_rgb  = cv2.cvtColor(original,  cv2.COLOR_BGR2RGB)
        processed_rgb = cv2.cvtColor(processed,  cv2.COLOR_GRAY2RGB)

        Image.fromarray(original_rgb).show(title="Original Image")
        Image.fromarray(processed_rgb).show(title="Processed Image")


# ────────────────────────────────────────────────────────────
# MAIN – Runs the full OCR pipeline
# ────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("   Image Text Recognition using EasyOCR")
    print("=" * 55)

    IMAGE_PATH  = "sample_image.jpg"   # change to your image filename if needed
    OUTPUT_PATH = "output.txt"

    # 1. Load original image
    original_image = load_image(IMAGE_PATH)

    # 2. Pre-process image for display purposes
    processed_image = preprocess_image(original_image)

    # 3. Extract text with EasyOCR (reads directly from file path)
    extracted_text = extract_text(IMAGE_PATH)

    # 4. Print the full extracted text to terminal
    if extracted_text:
        print("\n" + "─" * 55)
        print("  📄  Full Extracted Text:")
        print("─" * 55)
        print(extracted_text)
        print("─" * 55)

        # 5. Save text to output.txt
        save_text(extracted_text, OUTPUT_PATH)

    # 6. Display original and processed images side by side
    show_images(original_image, processed_image)

    print("\n[DONE] OCR process completed successfully! ✅")


if __name__ == "__main__":
    main()
