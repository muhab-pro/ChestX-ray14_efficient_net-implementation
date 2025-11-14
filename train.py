import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import copy
from sklearn.metrics import roc_auc_score
from utils import plot_training_history



def train_model2(model, train_loader, val_loader, 
                num_epochs=50, 
                learning_rate=0.001, 
                lr_schedule='step',
                lr_params={
                    'step': {'gamma': 0.5, 'step_size': 10},
                    'exp': {'gamma': 0.97},
                    'cosine': {'T_max': 50, 'eta_min': 0.00001},
                    'plateau': {'factor': 0.5, 'patience': 5, 'min_lr': 0.00001}
                },
                label_smoothing=0.0,
                weight_decay=0.0001,
                batch_size=None,
                model_name="XrayNet",
                early_stopping_patience=None):
    # Entraîne un modèle avec différentes stratégies d'ajustement du taux d'apprentissage
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation de l'appareil : {device}")
    
    # Libération de la mémoire CUDA
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Utilise la taille de lot du chargeur si non spécifiée
    if batch_size is None:
        batch_size = train_loader.batch_size
    
    model = model.to(device)
    
    # Stockage des paramètres du modèle pour le rapport
    model_params = {
        "Modèle": model_name,
        "Taille de lot": batch_size,
        "Taux d'apprentissage initial": learning_rate,
        "Planification du taux": lr_schedule,
        "Lissage d'étiquettes": label_smoothing,
        "Décroissance des poids": weight_decay,
        "Époques": num_epochs
    }
    
    # Ajout des paramètres spécifiques à chaque planificateur
    if lr_schedule in lr_params:
        for key, value in lr_params[lr_schedule].items():
            model_params[f"TA {key}"] = value
    
    # Fonction de perte
    criterion = nn.BCELoss()
    
    # Optimiseur avec décroissance des poids pour régularisation
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # Configuration du planificateur de taux d'apprentissage
    scheduler = None
    if lr_schedule == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=lr_params['step']['step_size'], 
            gamma=lr_params['step']['gamma']
        )
    elif lr_schedule == 'exp':
        scheduler = optim.lr_scheduler.ExponentialLR(
            optimizer, 
            gamma=lr_params['exp']['gamma']
        )
    elif lr_schedule == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=lr_params['cosine']['T_max'],
            eta_min=lr_params['cosine']['eta_min']
        )
    elif lr_schedule == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=lr_params['plateau']['factor'],
            patience=lr_params['plateau']['patience'],
            min_lr=lr_params['plateau']['min_lr'],
            verbose=True
        )
    
    # Suivi des métriques
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    train_aucs = []
    val_aucs = []
    lr_history = [learning_rate]
    
    # Variables pour l'arrêt précoce
    best_val_metric = 0.0
    best_model_state = None
    epochs_without_improvement = 0
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nÉpoque {epoch+1}/{num_epochs}, Taux actuel : {current_lr:.8f}")
        
        # Phase d'entraînement
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        batches_total = len(train_loader)
        batch_count = 0
        
        # Pour le calcul de l'AUC
        train_labels_list = []
        train_scores_list = []
        
        for images, labels in train_loader:
            images = images.to(device)
            
            # Application du lissage d'étiquettes
            smoothed_labels = labels.clone().float().unsqueeze(1).to(device)
            if label_smoothing > 0:
                smoothed_labels = smoothed_labels * (1 - label_smoothing) + (label_smoothing / 2)
            
            # Propagation avant
            outputs = model(images)
            loss = criterion(outputs, smoothed_labels)
            
            # Rétropropagation et optimisation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Suivi des métriques avec les étiquettes originales
            labels = labels.to(device).float().unsqueeze(1)
            running_loss += loss.item() * images.size(0)
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Collecte des données pour le calcul de l'AUC
            train_labels_list.extend(labels.cpu().numpy())
            train_scores_list.extend(outputs.cpu().detach().numpy())
            
            batch_count += 1
            print(f"Progression : {batch_count}/{batches_total} lots", end='\r')
        
        # Calcul des métriques d'entraînement
        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = correct / total
        
        # Calcul de l'AUC d'entraînement
        train_labels_array = np.array(train_labels_list).flatten()
        train_scores_array = np.array(train_scores_list).flatten()
        try:
            epoch_train_auc = roc_auc_score(train_labels_array, train_scores_array)
        except Exception as e:
            print(f"Attention : Impossible de calculer l'AUC d'entraînement : {e}")
            epoch_train_auc = 0.5
        
        train_losses.append(epoch_train_loss)
        train_accs.append(epoch_train_acc)
        train_aucs.append(epoch_train_auc)
        
        # Phase de validation
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        val_labels_list = []
        val_scores_list = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device).float().unsqueeze(1)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item() * images.size(0)
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                val_labels_list.extend(labels.cpu().numpy())
                val_scores_list.extend(outputs.cpu().numpy())
        
        epoch_val_loss = running_loss / len(val_loader.dataset)
        epoch_val_acc = correct / total
        
        val_labels_array = np.array(val_labels_list).flatten()
        val_scores_array = np.array(val_scores_list).flatten()
        try:
            epoch_val_auc = roc_auc_score(val_labels_array, val_scores_array)
        except Exception as e:
            print(f"Attention : Impossible de calculer l'AUC de validation : {e}")
            epoch_val_auc = 0.5
        
        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)
        val_aucs.append(epoch_val_auc)
        
        # Mise à jour du taux d'apprentissage selon le type de planificateur
        if lr_schedule == 'plateau':
            # ReduceLROnPlateau a besoin de val_loss comme métrique
            scheduler.step(epoch_val_loss)
        elif scheduler is not None:
            # Les autres planificateurs ont juste besoin d'appeler step()
            scheduler.step()
        
        # Enregistrement du taux d'apprentissage actuel
        lr_history.append(optimizer.param_groups[0]['lr'])
        
        # Affichage du résumé de l'époque
        print(f"Époque {epoch+1}/{num_epochs} : "
              f"Perte entraîn. : {epoch_train_loss:.4f}, "
              f"Préc. entraîn. : {epoch_train_acc:.4f}, "
              f"AUC entraîn. : {epoch_train_auc:.4f}, "
              f"Perte valid. : {epoch_val_loss:.4f}, "
              f"Préc. valid. : {epoch_val_acc:.4f}, "
              f"AUC valid. : {epoch_val_auc:.4f}")
        
        # Vérification de l'arrêt précoce
        current_val_metric = epoch_val_auc  # Utilisation de l'AUC comme métrique
        if current_val_metric > best_val_metric:
            best_val_metric = current_val_metric
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            
        if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
            print(f"\nArrêt précoce déclenché après {epoch+1} époques !")
            break
    
    # Calcul du temps d'entraînement
    training_time = time.time() - start_time
    hours, remainder = divmod(training_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    model_params["Temps d'entraînement"] = f"{int(hours)}h {int(minutes)}m {int(seconds)}s"
    
    # Chargement du meilleur modèle si l'arrêt précoce a été utilisé
    if early_stopping_patience is not None and best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Meilleur modèle chargé sur la base de l'AUC de validation.")
    
    # Enregistrement des métriques finales
    model_params["Préc. finale entraîn."] = f"{train_accs[-1]:.4f}"
    model_params["Préc. finale valid."] = f"{val_accs[-1]:.4f}"
    model_params["AUC finale entraîn."] = f"{train_aucs[-1]:.4f}"
    model_params["AUC finale valid."] = f"{val_aucs[-1]:.4f}"
    model_params["Meilleure AUC valid."] = f"{best_val_metric:.4f}"
    
    # Traçage de l'historique d'entraînement
    plot_training_history(
        train_losses, val_losses,
        train_accs, val_accs,
        train_aucs, val_aucs,
        lr_history=lr_history,
        model_params=model_params,
        model=model
    )
    
    return model