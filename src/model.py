import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. MODEL UTAMA: ATTENTION MIL

class AttentionMIL(nn.Module):
    def __init__(self, input_dim=40, hidden_dim=64, dropout_rate=0.5):
        super(AttentionMIL, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        h = self.feature_extractor(x)  
        a = self.attention(h)          
        a = F.softmax(a, dim=0)        
        z = torch.sum(a * h, dim=0, keepdim=True)  
        y_prob = self.classifier(z)    
        return y_prob, a


# 2. MODEL KOMPARASI 1: MAX POOLING MIL

class MaxMIL(nn.Module):
    def __init__(self, input_dim=40, hidden_dim=64, dropout_rate=0.5):
        super(MaxMIL, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        h = self.feature_extractor(x)
        # Ambil nilai fitur yang paling ekstrem/menonjol (Max) dari semua potongan audio
        z, _ = torch.max(h, dim=0, keepdim=True)
        y_prob = self.classifier(z)
        # Return None untuk nilai attention karena model ini tidak pakai mekanisme attention
        return y_prob, None


# 3. MODEL KOMPARASI 2: AVERAGE POOLING MIL

class AverageMIL(nn.Module):
    def __init__(self, input_dim=40, hidden_dim=64, dropout_rate=0.5):
        super(AverageMIL, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        h = self.feature_extractor(x)
        # Pukul rata (Mean/Average) semua fitur dari potongan audio
        z = torch.mean(h, dim=0, keepdim=True)
        y_prob = self.classifier(z)
        # Return None untuk nilai attention
        return y_prob, None