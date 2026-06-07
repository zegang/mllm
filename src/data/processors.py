import torch
import io
import cv2
import fitz # PyMuPDF
from PIL import Image
from torchvision import transforms

class MultiModalProcessor:
    """
    Handles the transformation of raw inputs (text, images, videos) 
    into tensors ready for the model.
    """
    def __init__(self, tokenizer, img_size=224, max_frames=4):
        self.tokenizer = tokenizer
        self.max_frames = max_frames
        self.img_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def process_text(self, text):
        """Converts raw string to token IDs."""
        return torch.tensor(self.tokenizer.encode(text))

    def process_image(self, image_path):
        """Loads and transforms a single image."""
        try:
            image = Image.open(image_path).convert('RGB')
            return self.img_transform(image)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return torch.zeros((3, 224, 224))

    def process_pdf_page(self, pdf_path, page_num):
        """Extracts the first embedded image from a specific PDF page and its text."""
        try:
            doc = fitz.open(pdf_path)
            page = doc.load_page(page_num)
            text = page.get_text()
            
            img_tensor = torch.zeros((3, 224, 224))
            image_list = page.get_images()

            if image_list:
                # Extract the first image object found on this page
                xref = image_list[0][0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                img_tensor = self.img_transform(img)

            doc.close()
            return img_tensor, text
        except Exception as e:
            print(f"Error processing PDF {pdf_path} page {page_num}: {e}")
            return torch.zeros((3, 224, 224)), ""

    def process_video(self, video_path):
        """Extracts and transforms frames from a video file."""
        cap = cv2.VideoCapture(video_path)
        frames = []
        while cap.isOpened() and len(frames) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(self.img_transform(Image.fromarray(frame)))
        cap.release()
        
        if not frames:
            return torch.zeros((self.max_frames, 3, 224, 224))
        
        video_tensor = torch.stack(frames)
        
        # Pad video with zero frames if it's shorter than max_frames
        if video_tensor.size(0) < self.max_frames:
            padding = torch.zeros(
                (self.max_frames - video_tensor.size(0), 3, 224, 224)
            )
            video_tensor = torch.cat([video_tensor, padding], dim=0)
            
        return video_tensor