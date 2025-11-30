"""flower-tutorial: A Flower / PyTorch app."""

from collections import OrderedDict
import os
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, Subset, random_split
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np

class Net(nn.Module):
    """ResNet18 adapted for 2-class Brain Tumor classification."""
    def __init__(self):
        super(Net, self).__init__()
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)

    def forward(self, x):
        return self.model(x)

def load_data(partition_id: int, num_partitions: int):
    """Load and partition the local Brain Tumor dataset using robust Dirichlet sampling."""
    
    # 1. Define Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # 2. Load Data
    root_dir = "data/brain_tumor_dataset/1/Dataset"
    ct_path = os.path.join(root_dir, "Brain Tumor CT scan Images")
    mri_path = os.path.join(root_dir, "Brain Tumor MRI images")
    
    ct_dataset = ImageFolder(root=ct_path, transform=transform)
    mri_dataset = ImageFolder(root=mri_path, transform=transform)
    full_dataset = ConcatDataset([ct_dataset, mri_dataset])

    # 3. Robust Dirichlet Partitioning Logic
    # ---------------------------------------------------------
    # We use a fixed seed to ensure all clients calculate the EXACT same split
    np.random.seed(42)
    alpha = 0.5  # Skew parameter (Lower = More Heterogeneous)
    
    # Get all labels
    labels = np.array(ct_dataset.targets + mri_dataset.targets)
    K = 2 # Number of classes
    
    # We create a list of indices for every client
    client_indices = [[] for _ in range(num_partitions)]
    
    for k in range(K):
        # Get all indices for class 'k' (e.g., all Tumor images)
        idx_k = np.where(labels == k)[0]
        np.random.shuffle(idx_k)
        
        # Sample proportions from Dirichlet distribution
        proportions = np.random.dirichlet(np.repeat(alpha, num_partitions))
        
        # --- SAFETY FIX ---
        # We assume proportions are valid since dirichlet sum is always 1.
        # We map these proportions to integer counts.
        # (np.cumsum avoids rounding errors dropping the last few images)
        split_points = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        
        # Split the indices for this class among clients
        idx_batch_split = np.split(idx_k, split_points)
        
        # Assign to clients
        for i in range(num_partitions):
            client_indices[i].extend(idx_batch_split[i])

    # Select indices for THIS client
    my_indices = client_indices[partition_id]
    
    # Fallback: If a client got 0 images (unlikely but possible with extreme alpha),
    # give them a random subset to prevent crash.
    if len(my_indices) == 0:
        print(f"Warning: Client {partition_id} received 0 samples. Assigning random subset.")
        my_indices = np.random.choice(len(full_dataset), 10, replace=False)

    my_partition = Subset(full_dataset, my_indices)
    # ---------------------------------------------------------

    # 4. Split into Train/Test (80% / 20%)
    train_len = int(0.8 * len(my_partition))
    # Ensure at least 1 sample in validation
    if train_len == len(my_partition):
        train_len -= 1
        
    val_len = len(my_partition) - train_len
    
    train_set, val_set = random_split(
        my_partition, 
        [train_len, val_len],
        generator=torch.Generator().manual_seed(42)
    )

    trainloader = DataLoader(train_set, batch_size=32, shuffle=True)
    testloader = DataLoader(val_set, batch_size=32)

    return trainloader, testloader

def train(net, trainloader, epochs, device):
    """Train the model on the training set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for batch in trainloader:
            images, labels = batch 
            optimizer.zero_grad()
            loss = criterion(net(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

    avg_trainloss = running_loss / len(trainloader)
    return avg_trainloss

def test(net, testloader, device):
    """Validate the model and calculate medical metrics."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for batch in testloader:
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            
            correct += (predicted == labels).sum().item()
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
    
    # Safety check for empty testloader
    if len(testloader) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    
    # Calculate Medical Metrics
    # 'zero_division=0' prevents crashes if a client has no positive samples
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    return loss, accuracy, precision, recall, f1

def get_weights(net):
    return [val.cpu().numpy() for _, val in net.state_dict().items()]

def set_weights(net, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)