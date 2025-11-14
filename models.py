import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights

class Swish(nn.Module):
    def forward(self, x):
        # Fonction d'activation Swish: x * sigmoid(x)
        return x * torch.sigmoid(x)

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=4):
        # Bloc Squeeze-and-Excitation pour attention sur les canaux
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Applique l'attention par canal
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        # Convolution séparable en profondeur: plus efficace qu'une convolution standard
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = Swish()

    def forward(self, x):
        # Convolution depthwise suivie d'une convolution pointwise
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)

class ChestXrayNet(nn.Module):
    def __init__(self):
        # Réseau CNN standard pour la classification des radiographies thoraciques
        super(ChestXrayNet, self).__init__()
        # Entrée: 3 canaux (RGB ou niveaux de gris convertis en 3 canaux)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Calcul de la taille aplatie
        # Après 4 couches de max-pooling, la taille se réduit de 200x200 -> 12x12
        self.flatten_size = 256 * 14 *14  # Ajusté pour une taille d'entrée de 224x224
        
        self.fc1 = nn.Linear(self.flatten_size, 512)
        self.bn5 = nn.BatchNorm1d(512)
        self.dropout = nn.Dropout(0.3)  # Couche dropout pour la régularisation
        self.fc2 = nn.Linear(512, 1)  # Classification binaire (sigmoid sera appliqué)
        
    def forward(self, x):
        # Couches convolutives
        x = self.conv1(x)
        #x = self.bn1(x)
        x = F.leaky_relu(x, negative_slope=0.01)
        x = self.pool1(x)
        x = self.dropout(x)
        
        x = self.conv2(x)
        #x = self.bn2(x)
        x = F.leaky_relu(x, negative_slope=0.01)
        x = self.pool2(x)
        x = self.dropout(x)
        
        x = self.conv3(x)
        #x = self.bn3(x)
        x = F.leaky_relu(x, negative_slope=0.01)
        x = self.pool3(x)
        x = self.dropout(x)
        
        x = self.conv4(x)
        #x = self.bn4(x)
        x = F.leaky_relu(x, negative_slope=0.01)
        x = self.pool4(x)
        x = self.dropout(x)
        
        # Aplatissement
        x = x.view(x.size(0), -1)
        
        # Couches entièrement connectées
        x = self.fc1(x)
        #x = self.bn5(x)
        x = F.leaky_relu(x, negative_slope=0.01)
        x = self.dropout(x)
        x = self.fc2(x)
        
        # Sigmoid pour la classification binaire
        x = torch.sigmoid(x)
        return x

class MiniEfficientNet(nn.Module):
    def __init__(self):
        # Version simplifiée d'EfficientNet pour la classification des radiographies
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            Swish()
        )

        self.block1 = nn.Sequential(
            DepthwiseSeparableConv(32, 64),
            SEBlock(64, reduction=2),
            nn.MaxPool2d(2)
        )

        self.block2 = nn.Sequential(
            DepthwiseSeparableConv(64, 128),
            SEBlock(128, reduction=2),
            nn.MaxPool2d(2)
        )

        self.block3 = nn.Sequential(
            DepthwiseSeparableConv(128, 256),
            SEBlock(256, reduction=2),
            nn.AdaptiveAvgPool2d(1)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        # Propagation avant à travers les blocs séquentiels
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.fc(x)
        return torch.sigmoid(x)

def create_vgg19_model(pretrained=True):
    # Crée un modèle VGG19 modifié pour la classification binaire des radiographies thoraciques
    # Chargement du modèle VGG19 préentraîné
    if pretrained:
        model = vgg19(weights=VGG19_Weights.DEFAULT)
    else:
        model = vgg19(weights=None)
    
    # Remplace le classificateur final pour la classification binaire
    # Le classificateur VGG19 a 6 couches, nous modifions la dernière
    num_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(num_features, 1)
    
    # Ajoute une activation sigmoid pour la sortie de classification binaire
    model.classifier.add_module('7', nn.Sigmoid())
    
    return model