import os
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Import depuis nos modules
from models import ChestXrayNet, MiniEfficientNet, create_vgg19_model
from utils import (
    load_data, ChestXRayDataset, AdjustBrightnessContrast, 
    create_mini_datasets, show_batch_images, evaluate_model
)
from train import train_model2
from hyperparameter_search import adaptive_hyperparameter_search

def set_seed(seed=42):
    # Définit la graine pour la reproductibilité
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Graine aléatoire définie à {seed}")

def get_device():
    # Récupère l'appareil à utiliser (CPU ou GPU)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation de l'appareil: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    return device

def setup_transforms():
    # Configure les transformations pour les datasets d'entraînement et de validation
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.RandomRotation(degrees=10)
        ], p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.2),
        AdjustBrightnessContrast(brightness_factor=0.8, contrast_factor=1.2),
        transforms.RandomCrop(size=(224, 224), padding=4),
        transforms.ToTensor(),
        transforms.Normalize([0.492, 0.492, 0.492], [0.229, 0.229, 0.229])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        AdjustBrightnessContrast(brightness_factor=0.8, contrast_factor=1.35),
        transforms.ToTensor(),
        transforms.Normalize([0.489, 0.489, 0.489], [0.228, 0.228, 0.228])
    ])
    
    return train_transforms, val_transforms

def create_dataloaders(train_df, val_df, test_df, train_transforms, val_transforms, batch_size=32):
    # Crée les DataLoaders PyTorch à partir des dataframes
    # Création des datasets
    train_dataset = ChestXRayDataset(dataframe=train_df, transform=train_transforms)
    val_dataset = ChestXRayDataset(dataframe=val_df, transform=val_transforms)
    test_dataset = ChestXRayDataset(dataframe=test_df, transform=val_transforms)
    
    # Création des chargeurs de données
    g = torch.Generator()
    g.manual_seed(67280421310721)  # Pour la reproductibilité du shuffle
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

def get_model(model_name):
    # Récupère un modèle par son nom
    if model_name == "chestxraynet":
        return ChestXrayNet()
    elif model_name == "efficient":
        return MiniEfficientNet()
    elif model_name == "vgg19":
        return create_vgg19_model(pretrained=True)
    else:
        raise ValueError(f"Modèle inconnu: {model_name}")

def train_and_evaluate(args):
    # Entraîne et évalue un modèle avec les paramètres donnés
    # Configuration
    set_seed(args.seed)
    device = get_device()
    train_transforms, val_transforms = setup_transforms()
    
    # Chargement des données
    train_df, val_df, test_df = load_data(
        args.csv_path, 
        args.image_dir,
        seed=args.seed
    )
    
    # Création de mini-datasets si demandé
    if args.mini_dataset:
        train_df, val_df, test_df = create_mini_datasets(
            train_df, val_df, test_df, 
            fraction=args.mini_fraction,
            seed=args.seed
        )
    
    # Création des dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_df, val_df, test_df,
        train_transforms, val_transforms,
        batch_size=args.batch_size
    )
    
    # Visualisation d'échantillons si demandé
    if args.show_samples:
        show_batch_images(train_loader, num_images=8)
    
    # Création du modèle
    model = get_model(args.model)
    model = model.to(device)
    print(f"Modèle {args.model} créé")
    
    # Entraînement du modèle
    trained_model = train_model2(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_schedule=args.lr_schedule,
        lr_params={
            'cosine': {'T_max': args.epochs, 'eta_min': args.min_lr},
            'step': {'gamma': args.lr_factor, 'step_size': args.step_size},
            'exp': {'gamma': args.lr_factor},
            'plateau': {'factor': args.lr_factor, 'patience': 5, 'min_lr': args.min_lr}
        },
        label_smoothing=args.label_smoothing,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        model_name=f"{args.model}_{args.lr_schedule}",
        early_stopping_patience=args.early_stopping
    )
    
    # Sauvegarde du modèle entraîné
    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, f"{args.model}_{args.train_func}.pth")
    torch.save(trained_model.state_dict(), model_path)
    print(f"Modèle sauvegardé dans {model_path}")
    
    # Évaluation sur l'ensemble de test
    print("\nÉvaluation sur l'ensemble de test:")
    evaluate_model(
        model=trained_model,
        test_loader=test_loader,
        device=device
    )

def run_hyperparameter_search_task(args):
    # Exécute la recherche d'hyperparamètres avec les paramètres donnés
    # Configuration
    set_seed(args.seed)
    device = get_device()
    train_transforms, val_transforms = setup_transforms()
    
    # Chargement des données
    train_df, val_df, test_df = load_data(
        args.csv_path,
        args.image_dir,
        seed=args.seed
    )
    
    # Toujours utiliser des mini-datasets pour la recherche d'hyperparamètres
    train_df, val_df, test_df = create_mini_datasets(
        train_df, val_df, test_df, 
        fraction=args.mini_fraction,
        seed=args.seed
    )
    
    # Création des dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_df, val_df, test_df,
        train_transforms, val_transforms,
        batch_size=args.batch_size
    )
    
    # Obtention de la classe du modèle
    model_class = None
    if args.model == "chestxraynet":
        model_class = ChestXrayNet
    elif args.model == "efficient":
        model_class = MiniEfficientNet
    else:
        raise ValueError(f"Le modèle {args.model} n'est pas pris en charge pour la recherche d'hyperparamètres")
    
    # Exécution de la recherche
    if args.adaptive_search:
        results_df = adaptive_hyperparameter_search(
            model_class=model_class,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            train_func=args.train_func,
            common_params={
                'num_epochs': args.epochs,
                'label_smoothings': [0.0, 0.05, 0.1],
                'batch_sizes': [args.batch_size]
            },
            train_model_params={
                'learning_rates': [0.001, 0.0003, 0.0001],
                'lr_factors': [0.8, 0.9, 0.95]
            },
            train_model2_params={
                'learning_rates': [0.001, 0.0003, 0.0001],
                'weight_decays': [0.0001, 0.001],
                'lr_schedules': ['cosine', 'step'],
                'lr_schedule_params': {
                    'cosine': {'T_max': args.epochs, 'eta_min': args.min_lr},
                    'step': {'gamma': 0.5, 'step_size': args.epochs // 4}
                }
            }
        )
    
    
    print("Recherche d'hyperparamètres terminée !")
    best_config = results_df.iloc[0]
    print(f"Meilleure configuration: {best_config.to_dict()}")
    
    # Entraînement d'un modèle final avec les meilleurs paramètres si demandé
    if args.train_best:
        print("\nEntraînement du modèle final avec les meilleurs paramètres...")
        model = model_class().to(device)
        
        trained_model = train_model2(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=args.epochs * 2,
            learning_rate=best_config['Learning Rate'],
            lr_schedule=best_config.get('LR Schedule', 'cosine'),
            lr_params={
                'cosine': {'T_max': args.epochs * 2, 'eta_min': args.min_lr},
                'step': {'gamma': 0.5, 'step_size': args.epochs // 2}
            },
            label_smoothing=best_config['Label Smoothing'],
            weight_decay=best_config.get('Weight Decay', 0.0001),
            batch_size=int(best_config['Batch Size']),
            model_name=f"Best_{args.model}",
            early_stopping_patience=args.early_stopping
        )
        
        # Sauvegarde du meilleur modèle
        os.makedirs(args.output_dir, exist_ok=True)
        model_path = os.path.join(args.output_dir, f"best_{args.model}.pth")
        torch.save(trained_model.state_dict(), model_path)
        print(f"Meilleur modèle sauvegardé dans {model_path}")
        
        # Évaluation sur l'ensemble de test
        print("\nÉvaluation du meilleur modèle sur l'ensemble de test:")
        evaluate_model(
            model=trained_model,
            test_loader=test_loader,
            device=device
        )

def main():
    csv_path = "C:\\Users\\lusip\\Documents\\Dauphine\\L3\\Semestre6\\Deep_s6\\projet_Fin_année\\Data_Entry_2017.csv"
    image_dir = "C:\\Users\\lusip\\Documents\\Dauphine\\L3\\Semestre6\\Deep_s6\\projet_Fin_année\\images"
    parser = argparse.ArgumentParser(description='Entraîner et évaluer des modèles de classification de radiographies thoraciques')
    
    # Sélection de tâche
    parser.add_argument('--task', type=str, default='train',
                        choices=['train', 'hyperparam_search'],
                        help='Tâche à effectuer: entraînement ou recherche d\'hyperparamètres')
    
    # Chemins des données
    parser.add_argument('--output_dir', type=str, default='./models',
                        help='Répertoire pour sauvegarder les modèles et résultats')
    
    # Options de mini-dataset
    parser.add_argument('--mini_dataset', action='store_true',
                        help='Utiliser un sous-ensemble plus petit pour expérimentation rapide')
    parser.add_argument('--mini_fraction', type=float, default=1/8,
                        help='Fraction de données à utiliser pour le mini-dataset')
    
    # Sélection du modèle et options d'entraînement
    parser.add_argument('--model', type=str, default='efficient',
                        choices=['chestxraynet', 'efficient', 'vgg19'],
                        help='Architecture du modèle à utiliser')
    parser.add_argument('--train_func', type=str, default='train_model2',
                        choices=['train_model2'],
                        help='Fonction d\'entraînement à utiliser')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Taille des lots pour l\'entraînement et l\'évaluation')
    parser.add_argument('--epochs', type=int, default=30,
                        help='Nombre d\'époques d\'entraînement')
    parser.add_argument('--learning_rate', type=float, default=0.00035,
                        help='Taux d\'apprentissage initial')
    parser.add_argument('--lr_factor', type=float, default=0.9,
                        help='Facteur de décroissance du taux d\'apprentissage')
    parser.add_argument('--lr_schedule', type=str, default='cosine',
                        choices=['step', 'cosine', 'exp', 'plateau'],
                        help='Programmation du taux d\'apprentissage (pour train_model2)')
    parser.add_argument('--min_lr', type=float, default=0.00025,
                        help='Taux d\'apprentissage minimum (pour cosine et plateau)')
    parser.add_argument('--step_size', type=int, default=10,
                        help='Taille de pas pour le planificateur StepLR')
    parser.add_argument('--label_smoothing', type=float, default=0.05,
                        help='Facteur de lissage des étiquettes')
    parser.add_argument('--weight_decay', type=float, default=0.0001,
                        help='Facteur de décroissance des poids (régularisation L2)')
    parser.add_argument('--early_stopping', type=int, default=None,
                        help='Patience pour l\'arrêt précoce (None pour désactiver)')
    
    # Options de recherche d'hyperparamètres
    parser.add_argument('--adaptive_search', action='store_true',
                        help='Utiliser une recherche adaptative d\'hyperparamètres')
    parser.add_argument('--train_best', action='store_true',
                        help='Entraîner un modèle final avec les meilleurs hyperparamètres')
    
    # Options diverses
    parser.add_argument('--seed', type=int, default=42,
                        help='Graine aléatoire pour la reproductibilité')
    parser.add_argument('--show_samples', action='store_true',
                        help='Afficher des exemples d\'images de l\'ensemble d\'entraînement')
    
    args = parser.parse_args()
    args.csv_path = csv_path
    args.image_dir = image_dir
    
    # Exécution de la tâche sélectionnée
    if args.task == 'train':
        train_and_evaluate(args)
    elif args.task == 'hyperparam_search':
        run_hyperparameter_search_task(args)

if __name__ == "__main__":
    main()