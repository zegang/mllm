import torch
from torch.utils.data import Dataset
import fitz
import os
from data.processors import MultiModalProcessor

class MultiModalDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_frames=4, max_context_length=512):
        self.processor = MultiModalProcessor(tokenizer, max_frames=max_frames)
        self.tokenizer = tokenizer
        self.max_context_length = max_context_length
        self.max_frames = max_frames
        
        self.flattened_samples = []
        self._prepare_samples(data_list)

    def _prepare_samples(self, data_list):
        """Expands PDFs into individual page/chunk samples."""
        for item in data_list:
            if item.get("pdf_path") and os.path.exists(item["pdf_path"]):
                doc = fitz.open(item["pdf_path"])
                for page_num in range(len(doc)):
                    # We add an entry for every page in the PDF
                    self.flattened_samples.append({
                        "type": "pdf",
                        "path": item["pdf_path"],
                        "page_num": page_num,
                        "caption": item.get("text", "")
                    })
                doc.close()
            else:
                item["type"] = "standard"
                self.flattened_samples.append(item)

    def __len__(self):
        return len(self.flattened_samples)

    def __getitem__(self, idx):
        sample = self.flattened_samples[idx]
        
        if sample["type"] == "pdf":
            image_tensor, page_text = self.processor.process_pdf_page(sample["path"], sample["page_num"])
            # Combine PDF text with the general annotation text
            full_text = f"{sample['caption']} {page_text}".strip()
            video_tensor = None 
        else:
            image_tensor = self.processor.process_image(sample.get("image_path"))
            video_tensor = self.processor.process_video(sample.get("video_path")) if sample.get("video_path") else None
            full_text = sample.get("text", "")

        # Calculate available text budget: 1 (image) + (max_frames if video)
        visual_offset = 1 + (self.max_frames if video_tensor is not None else 0)
        max_text_len = self.max_context_length - visual_offset

        tokens = self.tokenizer(
            full_text,
            truncation=True,
            max_length=max_text_len,
            return_tensors="pt"
        ).input_ids.squeeze(0)

        # Ensure image_tensor is always present for the model
        if image_tensor is None:
            image_tensor = torch.zeros(3, 224, 224)
            
        return tokens, image_tensor, video_tensor