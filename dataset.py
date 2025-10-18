import os
import requests
import zipfile
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

DATA_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
DATA_DIR = "tiny-imagenet-200"

def download_and_extract():
    """Download and extract the TinyImageNet dataset"""
    if not os.path.exists(DATA_DIR):
        print("Downloading TinyImageNet...")
        response = requests.get(DATA_URL, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        # Download with progress bar
        with open("tiny-imagenet-200.zip", "wb") as f, tqdm(
            desc="Downloading",
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for data in response.iter_content(chunk_size=1024):
                size = f.write(data)
                pbar.update(size)
        
        print("Extracting dataset...")
        with zipfile.ZipFile("tiny-imagenet-200.zip", 'r') as zip_ref:
            zip_ref.extractall(".")
        
        # Clean up zip file
        os.remove("tiny-imagenet-200.zip")
        print("Dataset ready!")

class TinyImageNet(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        
        # Set up paths
        if self.train:
            self.image_dir = os.path.join(root, 'train')
        else:
            self.image_dir = os.path.join(root, 'val')
        
        self.images = []
        self.labels = []
        
        # Load class mapping
        self.class_to_idx = {}
        with open(os.path.join(root, 'wnids.txt'), 'r') as f:
            for idx, line in enumerate(f.readlines()):
                self.class_to_idx[line.strip()] = idx
        
        # Load data
        if self.train:
            # Load training data
            for class_dir in os.listdir(self.image_dir):
                class_idx = self.class_to_idx[class_dir]
                images_dir = os.path.join(self.image_dir, class_dir, 'images')
                for img_file in os.listdir(images_dir):
                    self.images.append(os.path.join(images_dir, img_file))
                    self.labels.append(class_idx)
        else:
            # Load validation data
            val_annotations = os.path.join(root, 'val', 'val_annotations.txt')
            with open(val_annotations, 'r') as f:
                for line in f.readlines():
                    img_file, class_id, *_ = line.strip().split('\t')
                    self.images.append(os.path.join(self.image_dir, 'images', img_file))
                    self.labels.append(self.class_to_idx[class_id])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load and convert image
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
        
        return img, label

def get_data_loaders(batch_size=128, num_workers=2):
    # Enable memory pinning
    torch.backends.cudnn.benchmark = True
    """Create train and validation data loaders"""
    # Define transforms
    train_transform = transforms.Compose([
        transforms.RandomCrop(64, padding=8),  # Use padding instead of resize crop
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # Reduced intensity
        transforms.RandomRotation(15),  # Added rotation
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2)  # Added random erasing for regularization
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(64),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = TinyImageNet(DATA_DIR, train=True, transform=train_transform)
    val_dataset = TinyImageNet(DATA_DIR, train=False, transform=val_transform)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader
