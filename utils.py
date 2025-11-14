import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import inspect
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

class ChestXRayDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform
        
        # Conversion de 'label' en valeur numérique
        self.dataframe['numeric_label'] = self.dataframe['label'].map({'normal': 0, 'pneumonia': 1})
        
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx]['path']
        
        try:
            # Chargement de l'image avec PIL
            image = Image.open(img_path).convert('RGB')
            
            # Application des transformations
            if self.transform:
                image = self.transform(image)
                
            # Récupération de l'étiquette
            label = self.dataframe.iloc[idx]['numeric_label']
            
            return image, label
        
        except Exception as e:
            print(f"Erreur lors du chargement de l'image {img_path}: {e}")
            # Retourne un placeholder en cas d'erreur
            if self.transform:
                placeholder = torch.zeros((3, 224, 224))
                return placeholder, 0
            else:
                return Image.new('RGB', (224, 224)), 0

class AdjustBrightnessContrast:
    def __init__(self, brightness_factor=0.8, contrast_factor=1.5):
        # Application d'ajustements fixes de luminosité et de contraste
        self.brightness_factor = brightness_factor
        self.contrast_factor = contrast_factor
        
    def __call__(self, img):
        # Application de l'ajustement de luminosité (multiplication de tous les pixels)
        img_array = np.array(img).astype(float)
        img_array = img_array * self.brightness_factor
        
        # Application de l'ajustement de contraste
        # Formule : (x - mean) * contrast_factor + mean
        mean = np.mean(img_array, axis=(0, 1), keepdims=True)
        img_array = (img_array - mean) * self.contrast_factor + mean
        
        # Limitation des valeurs à une plage valide
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        
        return Image.fromarray(img_array.astype('uint8'))

def create_mini_datasets(train_df, val_df, test_df, fraction=1/8, seed=42):
    # Créer des versions réduites des datasets pour une expérimentation plus rapide
    # Calcul de la taille d'échantillon pour chaque dataset
    train_size = int(len(train_df) * fraction)
    val_size = int(len(val_df) * fraction)
    test_size = int(len(test_df) * fraction)
    
    # Création de mini-datasets avec échantillonnage stratifié pour maintenir la distribution des classes
    mini_train_df = pd.concat([
        train_df[train_df['label'] == 'normal'].sample(n=train_size//2, random_state=seed),
        train_df[train_df['label'] == 'pneumonia'].sample(n=train_size//2, random_state=seed)
    ])
    
    mini_val_df = pd.concat([
        val_df[val_df['label'] == 'normal'].sample(n=val_size//2, random_state=seed),
        val_df[val_df['label'] == 'pneumonia'].sample(n=val_size//2, random_state=seed)
    ])
    
    mini_test_df = pd.concat([
        test_df[test_df['label'] == 'normal'].sample(n=test_size//2, random_state=seed),
        test_df[test_df['label'] == 'pneumonia'].sample(n=test_size//2, random_state=seed)
    ])
    
    # Réinitialisation des indices
    mini_train_df = mini_train_df.reset_index(drop=True)
    mini_val_df = mini_val_df.reset_index(drop=True)
    mini_test_df = mini_test_df.reset_index(drop=True)
    
    print(f"Mini ensemble d'entraînement : {len(mini_train_df)} échantillons")
    print(f"Mini ensemble de validation : {len(mini_val_df)} échantillons")
    print(f"Mini ensemble de test : {len(mini_test_df)} échantillons")
    
    return mini_train_df, mini_val_df, mini_test_df

def show_batch_images(dataloader, num_images=8):
    # Affiche un lot d'images depuis un dataloader avec leurs étiquettes
    # Récupération d'un lot
    images, labels = next(iter(dataloader))
    
    # Conversion du format tenseur au format image
    images = images.numpy().transpose((0, 2, 3, 1))
    
    # Dénormalisation des images
    images = images * 0.5 + 0.5
    images = np.clip(images, 0, 1)
    
    # Création d'une grille pour afficher les images
    num_to_show = min(num_images, len(images))
    fig, axes = plt.subplots(2, num_to_show//2, figsize=(15, 6))
    axes = axes.flatten()
    
    for i in range(num_to_show):
        axes[i].imshow(images[i], cmap='gray')
        axes[i].set_title(f"Étiquette : {'Pneumonie' if labels[i] == 1 else 'Normal'}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def plot_training_history(train_losses, val_losses, train_accs, val_accs, 
                          train_aucs, val_aucs, lr_history=None, model_params=None, model=None):
    # Affichage de l'historique d'entraînement incluant l'AUC
    fig = plt.figure(figsize=(20, 15))
    
    # Création d'une grille pour les graphiques (2x3)
    gs = gridspec.GridSpec(3, 2, height_ratios=[3, 3, 2])
    
    # Graphique des pertes
    ax0 = plt.subplot(gs[0, 0])
    ax0.plot(train_losses, label='Perte en entraînement', color='blue')
    ax0.plot(val_losses, label='Perte en validation', color='orange')
    ax0.set_xlabel('Époques')
    ax0.set_ylabel('Perte')
    ax0.set_title('Courbe de perte')
    ax0.legend()
    ax0.grid(True)
    if len(train_losses) > 0:
        ax0.set_ylim(0, max(max(train_losses), max(val_losses)) * 1.1)

    # Graphique de précision
    ax1 = plt.subplot(gs[0, 1])
    ax1.plot(train_accs, label='Précision en entraînement', color='blue')
    ax1.plot(val_accs, label='Précision en validation', color='orange')
    ax1.set_xlabel('Époques')
    ax1.set_ylabel('Précision')
    ax1.set_title('Courbe de précision')
    ax1.legend()
    ax1.grid(True)
    ax1.set_ylim(0.5, 1)
    
    # Graphique AUC
    ax2 = plt.subplot(gs[1, 0])
    ax2.plot(train_aucs, label='AUC en entraînement', color='blue')
    ax2.plot(val_aucs, label='AUC en validation', color='orange')
    ax2.set_xlabel('Époques')
    ax2.set_ylabel('AUC')
    ax2.set_title('Courbe AUC')
    ax2.legend()
    ax2.grid(True)
    ax2.set_ylim(0.5, 1)
    
    # Graphique du taux d'apprentissage si fourni
    ax3 = plt.subplot(gs[1, 1])
    if lr_history is not None:
        ax3.plot(lr_history, label='Taux d\'apprentissage', color='green')
        ax3.set_xlabel('Époques')
        ax3.set_ylabel('Taux d\'apprentissage')
        ax3.set_title('Planification du taux d\'apprentissage')
        ax3.set_yscale('log')
        ax3.grid(True)
    
    # Ajout des paramètres du modèle et détails d'architecture comme texte
    ax4 = plt.subplot(gs[2, :])
    ax4.axis('off')
    
    # Extraction des détails d'architecture si le modèle est fourni
    if model is not None:
        # Comptage des différents types de couches
        conv_layers = 0
        fc_layers = 0
        bn_layers = 0
        dropout_rate = 0
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                conv_layers += 1
            elif isinstance(module, nn.Linear):
                fc_layers += 1
            elif isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
                bn_layers += 1
            elif isinstance(module, nn.Dropout):
                dropout_rate = module.p
        
        # Vérification si BatchNorm est utilisé dans le forward pass
        using_bn = False
        forward_code = inspect.getsource(model.forward)
        if 'self.bn' in forward_code and not all(line.strip().startswith('#') for line in forward_code.split('\n') if 'self.bn' in line):
            using_bn = True
        
        # Ajout des détails d'architecture à model_params
        if model_params is None:
            model_params = {}
        
        model_params["Architecture"] = f"{model.__class__.__name__}"
        model_params["Couches Conv"] = conv_layers
        model_params["Couches FC"] = fc_layers
        model_params["Couches BatchNorm"] = bn_layers
        model_params["Utilise BatchNorm"] = "Oui" if using_bn else "Non"
        model_params["Taux de Dropout"] = dropout_rate
    
    if model_params is not None:
        param_text = "Paramètres du Modèle:\n"
        
        # Formatage des paramètres
        for key, value in model_params.items():
            param_text += f"{key}: {value}\n"
        
        ax4.text(0.5, 0.5, param_text, verticalalignment='center', horizontalalignment='center',
                 fontsize=12, family='monospace', transform=ax4.transAxes)
    
    plt.tight_layout()
    plt.show()

def evaluate_model(model, test_loader, device):
    # Évaluation du modèle sur les données de test et retour des métriques
    model.eval()
    y_true = []
    y_pred = []
    y_scores = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device).float().unsqueeze(1)
            
            outputs = model(images)
            predicted = (outputs > 0.5).float()
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_scores.extend(outputs.cpu().numpy())
    
    # Aplatissement des listes
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    y_scores = np.array(y_scores).flatten()
    
    # Calcul des métriques
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_scores)
    
    # Affichage des résultats
    print(f"Exactitude de test : {accuracy:.4f}")
    print(f"Précision de test : {precision:.4f}")
    print(f"Rappel de test : {recall:.4f}")
    print(f"Score F1 de test : {f1:.4f}")
    print(f"AUC de test : {auc:.4f}")
    
    # Affichage de la matrice de confusion et du rapport de classification
    print("\nMatrice de confusion :")
    print(confusion_matrix(y_true, y_pred))
    print("\nRapport de classification :")
    print(classification_report(y_true, y_pred))
    
    return accuracy, precision, recall, f1, auc

def save_results_to_csv(results_df, filename="hyperparameter_results.csv"):
    # Sauvegarde des résultats des expériences dans un fichier CSV
    results_df.to_csv(filename, index=False)
    print(f"Résultats sauvegardés dans '{filename}'")

def load_data(csv_path, image_dir, seed=42):
    # Chargement des données depuis le fichier CSV et configuration des chemins d'images
    # Chargement des données CSV
    all_xray_df = pd.read_csv(csv_path)
    all_xray_df = all_xray_df[['Image Index', 'Finding Labels', 'Patient ID']]
    
    # Filtrage pour les cas de pneumonie/normal
    pneumonia_df = all_xray_df[
        (all_xray_df['Finding Labels'] == 'Pneumonia') |
        (all_xray_df['Finding Labels'] == 'Infiltration') |
        (all_xray_df['Finding Labels'] == 'No Finding') |
        (all_xray_df['Finding Labels'] == 'Pneumonia|Infiltration') |
        (all_xray_df['Finding Labels'] == 'Infiltration|Pneumonia')
    ].copy()
    
    # Ajout de la colonne d'étiquette
    pneumonia_df['label'] = pneumonia_df['Finding Labels'].apply(
        lambda x: 'normal' if x == 'No Finding' else 'pneumonia'
    )
    
    # Équilibrage du dataset
    pneumonia_df_negative = pneumonia_df[pneumonia_df['label'] == 'normal']
    pneumonia_df_positive = pneumonia_df[pneumonia_df['label'] == 'pneumonia']
    
    # Sous-échantillonnage de la classe majoritaire pour correspondre à la classe minoritaire
    if len(pneumonia_df_negative) > len(pneumonia_df_positive):
        pneumonia_df_majority_downsampled = pneumonia_df_negative.sample(
            n=len(pneumonia_df_positive), random_state=seed, replace=True
        )
        pneumonia_df = pd.concat([pneumonia_df_positive, pneumonia_df_majority_downsampled])
    elif len(pneumonia_df_positive) > len(pneumonia_df_negative):
        pneumonia_df_majority_downsampled = pneumonia_df_positive.sample(
            n=len(pneumonia_df_negative), random_state=seed, replace=True
        )
        pneumonia_df = pd.concat([pneumonia_df_negative, pneumonia_df_majority_downsampled])
    
    # Récupération des chemins d'images
    import os
    import glob
    all_image_paths = {os.path.basename(x): x for x in glob.glob(os.path.join(image_dir, '**', '*.png'), recursive=True)}
    pneumonia_df['path'] = pneumonia_df['Image Index'].map(all_image_paths.get)
    
    # Division train/val/test par patient
    unique_patients = pneumonia_df['Patient ID'].unique()
    from sklearn.model_selection import train_test_split
    
    train_patients, temp_patients = train_test_split(
        unique_patients, test_size=0.5, random_state=seed
    )
    val_patients, test_patients = train_test_split(
        temp_patients, test_size=0.2, random_state=seed
    )
    
    train_df = pneumonia_df[pneumonia_df['Patient ID'].isin(train_patients)].reset_index(drop=True)
    val_df = pneumonia_df[pneumonia_df['Patient ID'].isin(val_patients)].reset_index(drop=True)
    test_df = pneumonia_df[pneumonia_df['Patient ID'].isin(test_patients)].reset_index(drop=True)
    
    print(f"Entraînement : {len(train_df)}, Validation : {len(val_df)}, Test : {len(test_df)}")
    return train_df, val_df, test_df