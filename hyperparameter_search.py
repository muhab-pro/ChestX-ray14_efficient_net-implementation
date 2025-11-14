import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from train import train_model2
from utils import evaluate_model, save_results_to_csv


def adaptive_hyperparameter_search(model_class, train_loader, val_loader, test_loader, device,
                             train_func='train_model',
                             common_params={
                                 'num_epochs': 20,
                                 'label_smoothings': [0.05, 0.1],
                                 'batch_sizes': [32]
                             },
                             train_model_params={
                                 'learning_rates': [0.0003, 0.00025, 0.00035],
                                 'lr_factors': [0.9, 0.95, 0.8]
                             },
                             train_model2_params={
                                 'learning_rates': [0.0005, 0.0003],
                                 'weight_decays': [0.0001, 0.001],
                                 'lr_schedules': ['cosine', 'step'],
                                 'lr_schedule_params': {
                                     'cosine': {'T_max': 20, 'eta_min': 0.0001},
                                     'step': {'gamma': 0.5, 'step_size': 10}
                                 }
                             }):
    # Recherche adaptative d'hyperparamètres compatible avec train_model et train_model2
    # Les résultats seront stockés ici
    results = []
    
    # Extraction des paramètres communs
    num_epochs = common_params.get('num_epochs', 20)
    label_smoothings = common_params.get('label_smoothings', [0.0])
    batch_sizes = common_params.get('batch_sizes', [32])
    
    # Configuration des expériences selon la fonction d'entraînement sélectionnée
    
                        
    if train_func == 'train_model2':
        # Pour la fonction train_model2
        learning_rates = train_model2_params.get('learning_rates', [0.001])
        weight_decays = train_model2_params.get('weight_decays', [0.0001])
        lr_schedules = train_model2_params.get('lr_schedules', ['cosine'])
        lr_schedule_params = train_model2_params.get('lr_schedule_params', {})
        
        # Calcul du nombre total d'expériences
        total_experiments = len(learning_rates) * len(label_smoothings) * len(weight_decays) * len(lr_schedules) * len(batch_sizes)
        
        print(f"Exécution de {total_experiments} expériences avec train_model2 pour {num_epochs} époques chacune")
        print("-" * 80)
        
        # Création du fichier CSV
        result_file = 'hyperparameter_results_train_model2.csv'
        experiment_count = 0
        
        # Exécution des expériences
        for lr in learning_rates:
            for label_smoothing in label_smoothings:
                for weight_decay in weight_decays:
                    for lr_schedule in lr_schedules:
                        for batch_size in batch_sizes:
                            experiment_count += 1
                            print(f"Expérience {experiment_count}/{total_experiments}")
                            print(f"Paramètres : Taux d'apprentissage={lr}, Lissage d'étiquettes={label_smoothing}, "
                                  f"Décroissance des poids={weight_decay}, Planification du TA={lr_schedule}")
                            
                            # Création d'une instance du modèle
                            model = model_class().to(device)
                            
                            # Création des chargeurs avec la taille de lot actuelle si nécessaire
                            current_train_loader = train_loader
                            current_val_loader = val_loader
                            if batch_size != train_loader.batch_size:
                                current_train_loader = DataLoader(
                                    train_loader.dataset,
                                    batch_size=batch_size,
                                    shuffle=True
                                )
                                current_val_loader = DataLoader(
                                    val_loader.dataset,
                                    batch_size=batch_size,
                                    shuffle=False
                                )
                            
                            try:
                                # Récupération des paramètres spécifiques à chaque planificateur
                                current_lr_params = {}
                                for schedule_name, params in lr_schedule_params.items():
                                    current_lr_params[schedule_name] = params
                                
                                # Entraînement avec train_model2
                                trained_model = train_model2(
                                    model=model,
                                    train_loader=current_train_loader,
                                    val_loader=current_val_loader,
                                    num_epochs=num_epochs,
                                    learning_rate=lr,
                                    lr_schedule=lr_schedule,
                                    lr_params=current_lr_params,
                                    label_smoothing=label_smoothing,
                                    weight_decay=weight_decay,
                                    batch_size=batch_size,
                                    model_name=f"{model_class.__name__}_{lr_schedule}_Exp{experiment_count}"
                                )
                                
                                # Évaluation et enregistrement des résultats
                                accuracy, precision, recall, f1, auc = evaluate_model(
                                    model=trained_model,
                                    test_loader=test_loader,
                                    device=device
                                )
                                
                                # Stockage des résultats
                                experiment_result = {
                                    'Experiment': experiment_count,
                                    'Learning Rate': lr,
                                    'Label Smoothing': label_smoothing,
                                    'Weight Decay': weight_decay,
                                    'LR Schedule': lr_schedule,
                                    'Batch Size': batch_size,
                                    'Test Accuracy': accuracy,
                                    'Test Precision': precision,
                                    'Test Recall': recall,
                                    'Test F1 Score': f1,
                                    'Test AUC': auc,
                                    'Training Method': 'train_model2'
                                }
                                
                                results.append(experiment_result)
                                
                                # Sauvegarde incrémentale des résultats
                                result_df = pd.DataFrame(results)
                                save_results_to_csv(result_df, result_file)
                                
                                # Sauvegarde du modèle
                                model_filename = f'model_trainmodel2_{lr_schedule}_exp_{experiment_count}_f1_{f1:.4f}.pth'
                                torch.save(trained_model.state_dict(), model_filename)
                                
                            except Exception as e:
                                print(f"Erreur dans l'expérience {experiment_count}: {e}")
                            
                            print("-" * 80)
    else:
        raise ValueError("train_func doit être 'train_model2'")
    
    # Conversion des résultats en DataFrame
    result_df = pd.DataFrame(results)
    
    # Tri par score F1 (décroissant)
    result_df = result_df.sort_values('Test F1 Score', ascending=False)
    
    # Création de visualisations
    if len(result_df) > 0:
        # Création de visualisations des résultats
        plt.figure(figsize=(14, 10))
        
        if train_func == 'train_model':
            sns.barplot(x='Learning Rate', y='Test F1 Score', hue='Label Smoothing', data=result_df)
            plt.title('Scores F1 selon différents taux d\'apprentissage et valeurs de lissage d\'étiquettes')
        else:
            sns.barplot(x='LR Schedule', y='Test F1 Score', hue='Weight Decay', data=result_df)
            plt.title('Scores F1 selon différentes planifications du taux d\'apprentissage et décroissances des poids')
            
        plt.tight_layout()
        plt.show()
        
        # Graphique comparatif de toutes les métriques
        plt.figure(figsize=(12, 8))
        x = range(len(result_df))
        plt.plot(x, result_df['Test Accuracy'], 'o-', label='Exactitude')
        plt.plot(x, result_df['Test Precision'], 's-', label='Précision')
        plt.plot(x, result_df['Test Recall'], '^-', label='Rappel')
        plt.plot(x, result_df['Test F1 Score'], 'd-', label='Score F1')
        plt.plot(x, result_df['Test AUC'], '*-', label='AUC')
        plt.xticks(x, [f"Exp {i+1}" for i in x])
        plt.title('Comparaison des métriques entre les expériences')
        plt.xlabel('Expérience')
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    # Sauvegarde des résultats finaux
    final_file = f'final_hyperparameter_results_{train_func}.csv'
    save_results_to_csv(result_df, final_file)
    
    return result_df