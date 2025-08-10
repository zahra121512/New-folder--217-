import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import os
import sys

# Initialize BLIP model and processor
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

def caption_images(image_folder, output_file="captions.txt"):
    captions = {}
    if not os.path.isdir(image_folder):
        print(f"Error: Folder '{image_folder}' does not exist.")
        return captions

    image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
    if not image_files:
        print("No image files found in the folder.")
        return captions

    with open(output_file, "w", encoding="utf-8") as f:
        for filename in image_files:
            image_path = os.path.join(image_folder, filename)
            try:
                image = Image.open(image_path).convert('RGB')
                inputs = processor(images=image, return_tensors="pt")
                out = model.generate(**inputs)
                caption = processor.decode(out[0], skip_special_tokens=True)
                captions[filename] = caption
                print(f"{filename}: {caption}")
                f.write(f"{filename}: {caption}\n")
            except Exception as e:
                print(f"Failed to process {filename}: {e}")
    print(f"Captions saved to {output_file}")
    return captions

if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        folder = "images"  # Default folder
    caption_images(folder)