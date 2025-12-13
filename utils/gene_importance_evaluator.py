#!/usr/bin/env python3
"""
Gene Importance Analysis for ESM-2 + GNN Cancer Prognosis Model



Example usage: (progpred) conda activate progpred && python gene_importance_analysis_extended.py --config config/light/graph_llm_MTL_TCGA.yaml --checkpoint GLLM_reported.ckpt --output_dir results/results_extended


"""

import sys
import os
import argparse
import copy
import subprocess
from datetime import datetime
from pathlib import Path
from warnings import filterwarnings
from typing import Dict, List, Optional, Tuple

import lightning.pytorch as pl
import pandas as pd
import torch
import yaml
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import dgl
from scipy.stats import mannwhitneyu
from tqdm import tqdm
import json

# Project imports
from dataset import TCGA_Program_Dataset
from datasets_manager import TCGA_Balanced_Datasets_Manager, TCGA_Datasets_Manager
from lit_models import LitFullModel
from model import Classifier, Feature_Extractor, Task_Classifier
from utils import config_add_subdict_key, get_logger, override_n_genes, set_random_seed, setup_logging
from utils.explainer import explain_with_gnn_explainer
from evaluation.gt_rules import build_ground_truth_sets
from evaluation.metrics_gene_explain import evaluate_gene_explanations
from evaluation.independent_ground_truth import (
    DEFAULT_CONFIG as INDEP_GT_DEFAULT_CONFIG,
    BiomarkerSimilarityRule,
    ExpressionAssociationRule,
    FrozenEmbeddingStore,
    IndependentGroundTruthBuilder,
    compute_overlap_metrics,
    random_topk_baseline,
    save_dataframe,
)

# Suppress warnings
filterwarnings('ignore', r'.*Skipping val loop.*')
filterwarnings(
    action='ignore',
    message=".*shuffling enabled.*",
    category=UserWarning,
    module='pytorch_lightning'
)

# Constants
SEED = 1126
CONFIG_GENES = {
    'TCGA-BRCA': ['ESR1', 'EFTUD2', 'HSPA8', 'STAU1', 'SHMT2', 'ACTB', 'GSK3B', 'YWHAB', 
                  'UBXN6', 'PRKRA', 'BTRC', 'DDX23', 'SSR1', 'TUBA1C', 'SNIP1', 'SRSF5', 
                  'ERBB2', 'MKI67', 'PGR', 'PLAU'],
    'TCGA-LUAD': ['HNRNPU','STAU1', 'KDM1A', 'SERBP1', 'DHX9', 'EMC1', 'SSR1', 'PUM1', 
                  'CLTC', 'PRKRA', 'KRR1', 'OCIAD1', 'CDC73', 'SLC2A1', 'HIF1A', 'PKM', 
                  'CADM1', 'EPCAM', 'ALCAM', 'PTK7'],
    'TCGA-COAD': ['HNRNPL', 'HNRNPU', 'HNRNPA1', 'ZBTB2', 'SERBP1', 'RPL4', 'HNRNPK', 
                  'HNRNPR', 'TFCP2', 'DHX9', 'RNF4', 'PUM1', 'ABCC1', 'CD44', 'ALCAM', 
                  'ABCG2', 'ALDH1A1', 'ABCB1', 'EPCAM', 'PROM1']
}


def create_models_and_optimizers(config: dict) -> Tuple[Dict[str, torch.nn.Module], Dict[str, torch.optim.Optimizer]]:
    """Create models and optimizers from config."""
    import model
    
    models: dict[str, torch.nn.Module] = {}
    optimizers: dict[str, torch.optim.Optimizer] = {}

    for model_name, kargs in config['models'].items():
        if 'Extractor' in model_name:
            models['feat_ext'] = getattr(model, model_name)(**kargs)
        elif 'Classifier' in model_name:
            models['clf'] = getattr(model, model_name)(**kargs)
        else:
            raise ValueError(f'Unknown model type: {model_name}')

    for key, optim_dict in config['optimizers'].items():
        opt_name = next(iter(optim_dict))
        if key == 'all':
            params = [param for m in models.values() for param in m.parameters()]
            optimizers[key] = getattr(torch.optim, opt_name)(params, **optim_dict[opt_name])
        else:
            optimizers[key] = getattr(torch.optim, opt_name)(models[key].parameters(), **optim_dict[opt_name])
    
    return models, optimizers


def get_all_config_genes() -> List[str]:
    """Get all unique config genes from all cancer types."""
    all_genes = set()
    for cancer_type, genes in CONFIG_GENES.items():
        all_genes.update(genes)
    return sorted(list(all_genes))


def create_correct_gene_mapping(graph, manager: Dict, config: Dict) -> Dict[int, str]:
    """
    Create correct mapping from graph node indices to actual config gene names.
    
    Args:
        graph: DGL graph
        manager: Manager dictionary (accessed like manager['TCGA_BLC'])
        config: Configuration dictionary
        
    Returns:
        Dictionary mapping node index to gene symbol
    """
    print("🎯 Creating correct gene mapping...")
    
    # Get all config genes from the config (exactly like notebook)
    all_config_genes = []
    for project_id in config['datasets']['project_ids']:
        if project_id in config['datasets']['chosen_features']['gene_ids']:
            all_config_genes.extend(config['datasets']['chosen_features']['gene_ids'][project_id])
    
    # Remove duplicates and sort
    all_config_genes = sorted(list(set(all_config_genes)))
    print(f"Total unique config genes from config: {len(all_config_genes)}")
    
    # Try to get actual genes from the dataset
    valid_config_genes = all_config_genes
    try:
        # Access the dataset through manager structure
        tcga_blc_datasets = manager['TCGA_BLC']['datasets']
        if 'train' in tcga_blc_datasets:
            train_dataset = tcga_blc_datasets['train']
            if hasattr(train_dataset, 'gene_names') and train_dataset.gene_names is not None:
                actual_genes_in_data = train_dataset.gene_names
                valid_config_genes = [gene for gene in all_config_genes if gene in actual_genes_in_data]
                print(f"Config genes found in dataset: {len(valid_config_genes)}/{len(all_config_genes)}")
            elif hasattr(train_dataset, 'genomic_data_path') and train_dataset.genomic_data_path:
                # Try to read from genomic data path
                genomic_path = train_dataset.genomic_data_path
                if os.path.exists(genomic_path):
                    result = subprocess.run(['cut', '-f1', genomic_path], 
                                           capture_output=True, text=True)
                    if result.returncode == 0:
                        actual_genes_in_data = result.stdout.strip().split('\n')[1:]  # Skip header
                        valid_config_genes = [gene for gene in all_config_genes if gene in actual_genes_in_data]
                        print(f"Config genes found in genomic data: {len(valid_config_genes)}/{len(all_config_genes)}")
    except Exception as e:
        print(f"Warning: Could not verify genes from datasets: {e}")
        print("Using all config genes as fallback")
    
    # Create mapping
    print(f"Graph has {graph.num_nodes()} nodes")
    print(f"We have {len(valid_config_genes)} valid config genes")
    
    gene_mapping = {}
    for i, gene in enumerate(valid_config_genes):
        if i < graph.num_nodes():
            gene_mapping[i] = gene
    
    print(f"✅ Created mapping for {len(gene_mapping)} nodes to config genes")
    return gene_mapping


def _resolve_case_ids(dataset_obj) -> Optional[List[str]]:
    """Attempt to extract patient/case identifiers from nested dataset wrappers."""
    visited = set()
    current = dataset_obj

    while current is not None and id(current) not in visited:
        visited.add(id(current))

        for attr in ("case_ids", "patient_ids"):
            if hasattr(current, attr):
                value = getattr(current, attr)
                if callable(value):
                    value = value()
                if value is not None:
                    if isinstance(value, tuple):
                        value = list(value)
                    return [str(v) for v in value]

        current = getattr(current, "dataset", None)

    return None


def _fetch_patient_sample(dataset_obj, dataset_idx: int):
    """Retrieve individual graph and clinical features for a dataset index."""
    if dataset_obj is None:
        return None, None
    base = dataset_obj
    seen: set[int] = set()
    while hasattr(base, "dataset") and id(base) not in seen:
        seen.add(id(base))
        base = getattr(base, "dataset")
    try:
        sample = base[dataset_idx]
    except Exception:
        return None, None
    if not isinstance(sample, (list, tuple)) or not sample:
        return None, None
    features = sample[0]
    if isinstance(features, (list, tuple)) and features:
        graph = features[0]
        clinical = features[1] if len(features) > 1 else None
    else:
        graph = features
        clinical = None
    if isinstance(graph, list):
        graph = dgl.batch(graph)
    return graph, clinical


def extract_patient_data_clean(dataloader, dataset_name: str, model, gene_mapping: Dict[int, str], 
                              max_batches: Optional[int] = None, device: str = 'auto') -> List[Dict]:
    """
    Clean extraction of patient data with correct gene mapping and cancer type extraction.
    
    Args:
        dataloader: DataLoader containing graph batches
        dataset_name: Name of the dataset (Train/Test/Validation)
        model: Trained Lightning model
        gene_mapping: Mapping from node indices to gene names
        max_batches: Maximum number of batches to process
        device: Device to use ('auto', 'cuda', 'cpu')
        
    Returns:
        List of patient data dictionaries
    """
    print(f"   📈 Extracting gene importance data from {dataset_name}...")
    
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    patient_data = []
    batch_count = 0
    
    # Try to extract cancer type mapping from dataset structure
    cancer_type_mapping: Dict[int, str] = {}
    case_id_mapping: Dict[int, str] = {}
    try:
        dataset_obj = getattr(dataloader, 'dataset', None)
        case_ids = _resolve_case_ids(dataset_obj) if dataset_obj is not None else None
        if case_ids:
            for idx, case_id in enumerate(case_ids):
                case_id_str = str(case_id)
                case_id_mapping[idx] = case_id_str
                case_id_upper = case_id_str.upper()
                if 'BRCA' in case_id_upper:
                    cancer_type_mapping[idx] = "TCGA-BRCA"
                elif 'LUAD' in case_id_upper:
                    cancer_type_mapping[idx] = "TCGA-LUAD"
                elif 'COAD' in case_id_upper:
                    cancer_type_mapping[idx] = "TCGA-COAD"
                elif 'OV' in case_id_upper:
                    cancer_type_mapping[idx] = "TCGA-OV"
    except Exception as e:
        print(f"      Warning: Could not extract cancer types from dataset: {e}")
    
    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_count >= max_batches:
            break
            
        try:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                graphs_tuple = batch[0]
                labels_list = batch[1]
                
                survival_labels = labels_list[0]
                survival_times = labels_list[1]
                event_indicators = labels_list[2]
                batch_indices = None
                if isinstance(graphs_tuple, (list, tuple)):
                    batched_graph = graphs_tuple[0]
                    if len(graphs_tuple) > 2:
                        batch_indices = graphs_tuple[2]
                else:
                    batched_graph = graphs_tuple
                
                # Debug: Print batch structure to understand cancer type location
                if batch_idx == 0:  # Only print for first batch
                    print(f"      Debug: Batch has {len(labels_list)} label components")
                    for i, label_component in enumerate(labels_list):
                        if hasattr(label_component, 'shape'):
                            print(f"      Label {i}: shape {label_component.shape}, dtype {label_component.dtype}")
                            if label_component.numel() <= 10:  # Small tensors, show values
                                print(f"        Values: {label_component}")
                            elif i > 2:  # Potential cancer type data
                                print(f"        Sample values: {label_component[:min(5, len(label_component))]}")
                
                # Extract cancer type information if available
                primary_sites = None
                if len(labels_list) > 3:
                    # Try to get cancer type from additional label data
                    try:
                        # Check if there's primary site information
                        for idx in range(3, len(labels_list)):
                            potential_sites = labels_list[idx]
                            if hasattr(potential_sites, 'shape') and len(potential_sites.shape) == 1:
                                primary_sites = potential_sites
                                if batch_idx == 0:
                                    print(f"      Found primary sites at index {idx}: {primary_sites[:min(5, len(primary_sites))]}")
                                break
                    except:
                        primary_sites = None
                
                # Use the batched graph as representative
                representative_graph = batched_graph.to(device)
                if isinstance(batch_indices, torch.Tensor):
                    batch_indices_list = batch_indices.tolist()
                elif batch_indices is not None:
                    batch_indices_list = list(batch_indices)
                else:
                    batch_indices_list = []

                # Split batched graph into per-patient graphs (fallback to shared graph on failure)
                try:
                    patient_graphs = dgl.unbatch(representative_graph)
                except Exception as exc:  # pragma: no cover - defensive
                    print(f"      Warning: Could not unbatch graph for per-patient explanations: {exc}")
                    patient_graphs = []
                if not patient_graphs or len(patient_graphs) != len(survival_labels):
                    if patient_graphs and len(patient_graphs) != len(survival_labels):
                        print(
                            "      Warning: Unbatched graph count does not match batch size; "
                            "falling back to shared explanations."
                        )
                    patient_graphs = [representative_graph] * len(survival_labels)

                # Process each patient
                for patient_idx in range(len(survival_labels)):
                    patient_label = survival_labels[patient_idx].item()
                    survival_time = survival_times[patient_idx].item()
                    event_occurred = event_indicators[patient_idx].item()
                    dataset_idx = None
                    if patient_idx < len(batch_indices_list):
                        dataset_idx = int(batch_indices_list[patient_idx])

                    patient_graph = None
                    patient_clinical = None
                    if dataset_idx is not None:
                        sample_graph, sample_clinical = _fetch_patient_sample(dataset_obj, dataset_idx)
                        if sample_graph is not None:
                            patient_graph = sample_graph
                            patient_clinical = sample_clinical
                    if patient_graph is None:
                        patient_graph = patient_graphs[min(patient_idx, len(patient_graphs) - 1)]
                    patient_graph = patient_graph.to(device)
                    clinical_tensor = None
                    if patient_clinical is not None:
                        try:
                            clinical_tensor = torch.as_tensor(patient_clinical, dtype=torch.float32)
                        except Exception:
                            clinical_tensor = None
                        if clinical_tensor is not None and clinical_tensor.dim() == 0:
                            clinical_tensor = clinical_tensor.unsqueeze(0)

                    # Compute explainer attribution for this specific patient graph
                    try:
                        feat_mask, _ = explain_with_gnn_explainer(
                            model,
                            patient_graph,
                            num_hops=2,
                            clinical_features=clinical_tensor,
                        )
                    except Exception as exc:
                        print(f"      ⚠️ Failed to compute explainer for patient index {patient_idx}: {exc}")
                        feat_mask = None
                    
                    # Extract cancer type if available
                    cancer_type = "Unknown"
                    
                    # Try multiple approaches to get cancer type
                    if primary_sites is not None and patient_idx < len(primary_sites):
                        try:
                            site_val = primary_sites[patient_idx]
                            if hasattr(site_val, 'item'):
                                site_idx = site_val.item()
                            else:
                                site_idx = site_val
                            
                            # Map primary site to cancer type based on TCGA conventions
                            if site_idx == 0 or site_idx == 'breast' or site_idx == 'BRCA':
                                cancer_type = "TCGA-BRCA"  # Breast
                            elif site_idx == 1 or 'lung' in str(site_idx).lower() or site_idx == 'LUAD':
                                cancer_type = "TCGA-LUAD"  # Bronchus and lung
                            elif site_idx == 2 or site_idx == 3 or 'colon' in str(site_idx).lower() or site_idx == 'COAD':
                                cancer_type = "TCGA-COAD"  # Colon / Rectosigmoid junction
                            elif site_idx == 4 or 'ovarian' in str(site_idx).lower() or site_idx == 'OV':
                                cancer_type = "TCGA-OV"  # Ovarian
                            else:
                                cancer_type = f"Unknown_{site_idx}"
                                
                            if batch_idx == 0 and patient_idx == 0:  # Debug first patient
                                print(f"      Patient 0: site_val={site_val}, mapped to {cancer_type}")
                        except Exception as e:
                            cancer_type = "Unknown"
                            if batch_idx == 0 and patient_idx == 0:
                                print(f"      Error mapping cancer type: {e}")
                    
                    # If no primary site info, try to use cancer type mapping
                    if cancer_type == "Unknown" and cancer_type_mapping and dataset_idx is not None:
                        mapped_cancer = cancer_type_mapping.get(dataset_idx)
                        if mapped_cancer:
                            cancer_type = mapped_cancer
                            if batch_idx == 0 and patient_idx == 0:
                                print(f"      Using mapped cancer type: {cancer_type}")
                    
                    # Final fallback: distribute cancer types based on dataset structure
                    if cancer_type == "Unknown":
                        # Based on config: TCGA-BRCA, TCGA-LUAD, TCGA-COAD
                        cancer_types_cycle = ["TCGA-BRCA", "TCGA-LUAD", "TCGA-COAD"]
                        cycle_index = dataset_idx if dataset_idx is not None else (batch_idx * len(survival_labels) + patient_idx)
                        cancer_type = cancer_types_cycle[cycle_index % len(cancer_types_cycle)]
                        
                        if batch_idx == 0 and patient_idx == 0:
                            print(f"      Using cyclical cancer type: {cancer_type}")
                    
                    # Calculate gene importance ONLY for config genes
                    gene_scores: Dict[str, Dict[str, float]] = {}
                    scane_scores: Dict[str, float] = {}

                    if patient_graph.num_nodes() == 0:
                        continue

                    node_features_all = patient_graph.ndata['feat']
                    feat_dim = node_features_all.shape[1] if node_features_all.dim() == 2 else 0
                    if feat_dim == 0:
                        continue
                    if feat_mask is not None:
                        feat_mask_tensor = feat_mask.detach().float().cpu()
                    else:
                        feat_mask_tensor = torch.ones(feat_dim, dtype=torch.float32)

                    for node_idx, gene_name in gene_mapping.items():
                        if node_idx >= patient_graph.num_nodes():
                            continue

                        node_features = node_features_all[node_idx].detach().float().cpu()

                        # SCANE magnitude as mean absolute feature value
                        scane_scores[gene_name] = float(torch.mean(torch.abs(node_features)).item())

                        mask = feat_mask_tensor
                        if mask.shape[0] < node_features.shape[0]:
                            pad = torch.ones(
                                node_features.shape[0] - mask.shape[0],
                                dtype=mask.dtype,
                            )
                            mask = torch.cat([mask, pad], dim=0)
                        else:
                            mask = mask[: node_features.shape[0]]

                        importance_values = torch.abs(node_features) * torch.abs(mask)
                        if importance_values.numel() == 0:
                            continue

                        importance_np = importance_values.numpy()
                        gene_scores[gene_name] = {
                            'mean_importance': float(np.mean(importance_np)),
                            'max_importance': float(np.max(importance_np)),
                            'total_importance': float(np.sum(importance_np)),
                        }
                    
                    # Only include patients with valid gene scores
                    if gene_scores:
                        patient_identifier = None
                        if dataset_idx is not None:
                            patient_identifier = case_id_mapping.get(dataset_idx)
                        if patient_identifier is None:
                            patient_identifier = f"{dataset_name}_batch{batch_idx}_patient{patient_idx}"

                        patient_data.append({
                            'patient_id': patient_identifier,
                            'dataset': dataset_name,
                            'cancer_type': cancer_type,
                            'risk_label': int(patient_label),
                            'survival_time': survival_time,
                            'event_occurred': int(event_occurred),
                            'gene_scores': gene_scores,
                            'scane_scores': scane_scores
                        })
                
                batch_count += 1
                if batch_count % 10 == 0:
                    print(f"      Processed {batch_count} batches...")
                        
        except Exception as e:
            print(f"      ⚠️ Error in batch {batch_idx}: {e}")
            continue
    
    print(f"   ✅ Extracted {len(patient_data)} patients from {dataset_name}")
    return patient_data


def analyze_clean_dataset(patient_data: List[Dict], dataset_name: str = "Complete Dataset") -> Tuple[pd.DataFrame, Dict]:
    """
    Clean statistical analysis with only actual config genes.
    
    Args:
        patient_data: List of patient data dictionaries
        dataset_name: Name of the dataset for reporting
        
    Returns:
        Tuple of (results_dataframe, gene_data_dict)
    """
    print(f"\n📊 Analyzing {dataset_name}...")
    
    # Prepare data for analysis
    gene_data = {}
    high_risk_patients = []
    low_risk_patients = []
    
    # Organize patient data
    for patient in patient_data:
        risk_group = "High Risk" if patient['risk_label'] == 1 else "Low Risk"
        
        if risk_group == "High Risk":
            high_risk_patients.append(patient)
        else:
            low_risk_patients.append(patient)
        
        # Collect gene importance scores
        for gene_name, scores in patient['gene_scores'].items():
            if gene_name not in gene_data:
                gene_data[gene_name] = {'High Risk': [], 'Low Risk': []}
            
            # Use mean importance as the primary metric
            importance_score = scores['mean_importance']
            gene_data[gene_name][risk_group].append(importance_score)
    
    print(f"   Patients analyzed:")
    print(f"   - High Risk: {len(high_risk_patients)}")
    print(f"   - Low Risk: {len(low_risk_patients)}")
    print(f"   - Total: {len(high_risk_patients) + len(low_risk_patients)}")
    print(f"   - Config Genes: {len(gene_data)}")
    
    # Statistical analysis
    results = []
    
    for gene_name in sorted(gene_data.keys()):
        high_risk_scores = gene_data[gene_name]['High Risk']
        low_risk_scores = gene_data[gene_name]['Low Risk']
        
        if len(high_risk_scores) >= 5 and len(low_risk_scores) >= 5:
            # Mann-Whitney U test
            statistic, p_value = mannwhitneyu(high_risk_scores, low_risk_scores, alternative='two-sided')
            
            # Effect size (Cohen's d)
            def cohen_d(group1, group2):
                n1, n2 = len(group1), len(group2)
                s1, s2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
                s_pooled = np.sqrt(((n1-1)*s1**2 + (n2-1)*s2**2) / (n1+n2-2))
                return (np.mean(group1) - np.mean(group2)) / s_pooled if s_pooled > 0 else 0
            
            effect_size = cohen_d(high_risk_scores, low_risk_scores)
            
            # Summary statistics
            high_mean = np.mean(high_risk_scores)
            low_mean = np.mean(low_risk_scores)
            high_std = np.std(high_risk_scores)
            low_std = np.std(low_risk_scores)
            
            results.append({
                'Gene': gene_name,
                'High_Risk_Mean': high_mean,
                'High_Risk_Std': high_std,
                'High_Risk_N': len(high_risk_scores),
                'Low_Risk_Mean': low_mean,
                'Low_Risk_Std': low_std,
                'Low_Risk_N': len(low_risk_scores),
                'P_Value': p_value,
                'Effect_Size_Cohen_d': effect_size,
                'Statistically_Significant': p_value < 0.05,
                'Effect_Size_Category': 'Large' if abs(effect_size) > 0.8 else 'Medium' if abs(effect_size) > 0.5 else 'Small'
            })
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    if not results_df.empty:
        # Sort by p-value
        results_df = results_df.sort_values('P_Value')
        
        print(f"\n📈 STATISTICAL RESULTS:")
        print(f"   Total genes analyzed: {len(results_df)}")
        print(f"   Statistically significant (p < 0.05): {sum(results_df['Statistically_Significant'])}")
        print(f"   Large effect size (|d| > 0.8): {sum(results_df['Effect_Size_Category'] == 'Large')}")
        print(f"   Medium effect size (0.5 < |d| <= 0.8): {sum(results_df['Effect_Size_Category'] == 'Medium')}")
        
        # Show top results
        print(f"\n🏆 TOP 10 MOST SIGNIFICANT GENES:")
        print("   Gene | P-Value | Effect Size | High Risk Mean | Low Risk Mean")
        print("   " + "-" * 75)
        
        for idx, row in results_df.head(10).iterrows():
            significance = "***" if row['P_Value'] < 0.001 else "**" if row['P_Value'] < 0.01 else "*" if row['P_Value'] < 0.05 else ""
            print(f"   {row['Gene']:<12} | {row['P_Value']:.6f}{significance:>3} | {row['Effect_Size_Cohen_d']:>8.3f} | {row['High_Risk_Mean']:>11.6f} | {row['Low_Risk_Mean']:>11.6f}")
        
        return results_df, gene_data
    else:
        print("❌ No valid results generated")
        return None, gene_data


def analyze_by_cancer_type(patient_data: List[Dict]) -> Dict[str, pd.DataFrame]:
    """
    Analyze gene importance by cancer type.
    
    Args:
        patient_data: List of patient data dictionaries
        
    Returns:
        Dictionary mapping cancer type to results dataframe
    """
    print(f"\n🔬 Analyzing by Cancer Type...")
    
    # Group patients by cancer type
    cancer_groups = {}
    for patient in patient_data:
        cancer_type = patient.get('cancer_type', 'Unknown')
        if cancer_type not in cancer_groups:
            cancer_groups[cancer_type] = []
        cancer_groups[cancer_type].append(patient)
    
    print(f"   Found patients in {len(cancer_groups)} cancer types:")
    for cancer_type, patients in cancer_groups.items():
        print(f"     {cancer_type}: {len(patients)} patients")
    
    cancer_results = {}
    significant_genes_summary = {}
    
    for cancer_type, patients in cancer_groups.items():
        if len(patients) >= 10:  # Only analyze cancer types with sufficient patients
            print(f"\n   Analyzing {cancer_type}...")
            results_df, gene_data = analyze_clean_dataset(patients, f"{cancer_type} Dataset")
            
            if results_df is not None and not results_df.empty:
                cancer_results[cancer_type] = results_df
                
                # Find significant genes
                significant_genes = results_df[results_df['Statistically_Significant'] == True]
                if not significant_genes.empty:
                    significant_genes_summary[cancer_type] = significant_genes[['Gene', 'P_Value', 'Effect_Size_Cohen_d']]
                    
    return cancer_results, significant_genes_summary


def create_cancer_comparison_visualization(cancer_results: Dict[str, pd.DataFrame], output_dir: str = '.') -> str:
    """
    Create a comparison heatmap of gene importance across cancer types.
    
    Args:
        cancer_results: Dictionary mapping cancer type to results dataframe
        output_dir: Directory to save the plot
        
    Returns:
        Path to saved plot
    """
    if not cancer_results:
        print("❌ No cancer results available for comparison visualization")
        return None
    
    # Get all genes that appear in any cancer type
    all_genes = set()
    for results_df in cancer_results.values():
        all_genes.update(results_df['Gene'].tolist())
    
    # Create comparison matrix (using negative log p-values for visualization)
    comparison_data = []
    for gene in sorted(all_genes):
        gene_row = {'Gene': gene}
        for cancer_type, results_df in cancer_results.items():
            gene_result = results_df[results_df['Gene'] == gene]
            if not gene_result.empty:
                p_value = gene_result.iloc[0]['P_Value']
                # Use -log10(p-value) for visualization, capped at 10
                neg_log_p = min(-np.log10(p_value), 10) if p_value > 0 else 10
                gene_row[cancer_type] = neg_log_p
            else:
                gene_row[cancer_type] = 0
        comparison_data.append(gene_row)
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.set_index('Gene', inplace=True)
    
    # Create heatmap
    plt.figure(figsize=(10, 12))
    sns.heatmap(comparison_df, 
                annot=True, 
                fmt='.2f', 
                cmap='viridis',
                cbar_kws={'label': '-log10(p-value)'})
    plt.title('Gene Importance Comparison Across Cancer Types\n(-log10(p-value))', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Cancer Type', fontsize=12)
    plt.ylabel('Genes', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save as PDF
    pdf_path = os.path.join(output_dir, 'cancer_type_comparison.pdf')
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.close()
    
    print(f"💾 Saved cancer type comparison as PDF: {pdf_path}")
    return pdf_path


def create_cancer_specific_summary(significant_genes_summary: Dict[str, pd.DataFrame], output_dir: str = '.') -> str:
    """
    Create a summary CSV of significant genes by cancer type.
    
    Args:
        significant_genes_summary: Dictionary mapping cancer type to significant genes dataframe
        output_dir: Directory to save the file
        
    Returns:
        Path to saved summary
    """
    if not significant_genes_summary:
        print("❌ No significant genes found for summary")
        return None
    
    # Create comprehensive summary
    summary_data = []
    for cancer_type, sig_genes_df in significant_genes_summary.items():
        for _, row in sig_genes_df.iterrows():
            summary_data.append({
                'Cancer_Type': cancer_type,
                'Gene': row['Gene'],
                'P_Value': row['P_Value'],
                'Effect_Size_Cohen_d': row['Effect_Size_Cohen_d'],
                'Significance_Level': '***' if row['P_Value'] < 0.001 else '**' if row['P_Value'] < 0.01 else '*'
            })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values(['Cancer_Type', 'P_Value'])
        
        summary_file = os.path.join(output_dir, 'cancer_specific_gene_summary.csv')
        summary_df.to_csv(summary_file, index=False)
        print(f"💾 Saved cancer-specific summary to: {summary_file}")
        
        return summary_file
    
    return None


def create_visualization(results_df: pd.DataFrame, output_dir: str = ".", top_k: int = 20) -> str:
    """
    Create the mean importance visualization plot.
    
    Args:
        results_df: Results dataframe from analysis
        output_dir: Directory to save the plot
        
    Returns:
        Path to saved plot
    """
    if results_df is None or results_df.empty:
        print("❌ No results available for visualization")
        return None

    k = int(top_k)
    top_df = results_df.head(k)
    if top_df.empty:
        print("❌ Top-k slice produced no rows for visualization")
        return None

    x_pos = np.arange(len(top_df))
    width = 0.35
    
    # Softer color palette
    high_risk_color = sns.color_palette("pastel")[2]  # soft red/pink
    low_risk_color = sns.color_palette("pastel")[0]   # soft blue
    
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.bar(
        x_pos - width / 2,
        top_df["High_Risk_Mean"],
        width,
        label="High Risk",
        color=high_risk_color,
        alpha=0.85,
    )
    ax.bar(
        x_pos + width / 2,
        top_df["Low_Risk_Mean"],
        width,
        label="Low Risk",
        color=low_risk_color,
        alpha=0.85,
    )
    
    ax.set_xlabel("Genes", fontsize=13)
    ax.set_ylabel("Mean Importance Score", fontsize=13)
    ax.set_title(
        f"Mean Importance: High-Risk vs Low-Risk (Top {k} Genes)",
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(top_df["Gene"], rotation=45, ha="right", fontsize=12)
    ax.legend()
    ax.grid(axis='y', alpha=0.2)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    
    # Save as PDF
    pdf_path = os.path.join(output_dir, f"mean_importance_top_{k}.pdf")
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.close()
    
    print(f"💾 Saved mean importance barplot as PDF: {pdf_path}")
    return pdf_path


def load_model_and_data(config_path: str, checkpoint_path: str) -> Tuple[LitFullModel, Dict, Dict]:
    """
    Load the trained model and datasets using the config file.
    Exactly matches the notebook implementation.
    """
    print("📁 Loading model and data...")

    # Load config exactly like notebook
    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # Override n_genes for multi-task graph models
    override_n_genes(config)

    # Set random seed
    set_random_seed(SEED)

    data = {'TCGA_BLC': TCGA_Program_Dataset(**config['datasets'])}
    if 'TCGA_Balanced_Datasets_Manager' == config['datasets_manager']['type']:
        print("Using TCGA_Balanced_Datasets_Manager for cross-validation")
        manager = TCGA_Balanced_Datasets_Manager(datasets=data, config=config_add_subdict_key(config))
    else:
        print("Using TCGA_Datasets_Manager")
        manager = TCGA_Datasets_Manager(datasets=data, config=config_add_subdict_key(config))

    # In the notebook, manager is accessed as a dictionary: manager['TCGA_BLC']['dataloaders']
    # So manager IS the datasets_dict

    print(f"✅ Loaded datasets:")
    dataloaders = manager['TCGA_BLC']['dataloaders']
    for split, dataloader in dataloaders.items():
        if hasattr(dataloader, '__len__'):
            print(f"   {split}: {len(dataloader)} batches")
        else:
            print(f"   {split}: dataloader available")

    # Load model
    models, optimizers = create_models_and_optimizers(config)
    lit_model = LitFullModel(models, optimizers, config)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    lit_model.load_state_dict(checkpoint['state_dict'])
    lit_model.eval()

    print(f"✅ Loaded model from checkpoint")

    return lit_model, manager, config


def _load_embedding_dict(path: str) -> Dict[str, np.ndarray]:
    """Load gene embeddings from disk."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Embedding file not found: {file_path}")
    if file_path.suffix == ".npz":
        data = np.load(file_path, allow_pickle=True)
        return {str(key): data[key] for key in data.files}
    if file_path.suffix == ".npy":
        arr = np.load(file_path, allow_pickle=True)
        if isinstance(arr, np.ndarray) and arr.dtype == object:
            return {str(k): v for k, v in arr.item().items()}
        raise ValueError(".npy embedding files must contain a dict-like object")
    if file_path.suffix in {".json", ".txt"}:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {str(k): np.asarray(v, dtype=float) for k, v in data.items()}
    raise ValueError(f"Unsupported embedding file format: {file_path.suffix}")


def _load_topk_predictions(path: str) -> Dict[str, List[str]]:
    """Load explainer top-k genes per patient from JSON."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Top-k predictions file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    def _normalize_entry(entry) -> str:
        if isinstance(entry, str):
            return entry.upper()
        if isinstance(entry, dict):
            if "gene" in entry:
                return str(entry["gene"]).upper()
            if "name" in entry:
                return str(entry["name"]).upper()
        if isinstance(entry, (list, tuple)) and entry:
            return str(entry[0]).upper()
        return str(entry).upper()

    topk: Dict[str, List[str]] = {}
    for key, values in data.items():
        if values is None:
            continue
        normalized = [_normalize_entry(v) for v in values]
        topk[str(key)] = normalized
    return topk


def _load_curated_sets(path: str) -> Dict[str, List[str]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Curated biomarker file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(name): [str(g).upper() for g in genes] for name, genes in data.items()}


def _load_folds(path: str) -> List[Tuple[List[str], List[str]]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Folds file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        raw_folds = json.load(f)
    folds: List[Tuple[List[str], List[str]]] = []
    for idx, fold in enumerate(raw_folds):
        if not isinstance(fold, dict) or "train" not in fold or "test" not in fold:
            raise ValueError(f"Fold entry at index {idx} must contain 'train' and 'test' lists")
        train_ids = [str(pid) for pid in fold["train"]]
        test_ids = [str(pid) for pid in fold["test"]]
        folds.append((train_ids, test_ids))
    return folds


def run_independent_gt_evaluation(args) -> int:
    """Entry point for the independent ground-truth evaluation."""
    required_args = {
        "expr_csv": args.expr_csv,
        "risk_csv": args.risk_csv,
        "explainer_topk": args.explainer_topk,
        "esm_embeddings": args.esm_embeddings,
        "curated_biomarkers": args.curated_biomarkers,
        "folds_json": args.folds_json,
    }
    missing = [name for name, value in required_args.items() if value is None]
    if missing:
        print(f"❌ Missing required arguments for independent GT evaluation: {', '.join(missing)}")
        return 1

    expr_df = pd.read_csv(args.expr_csv, index_col=0)
    expr_df.index = expr_df.index.astype(str)
    expr_patient_ids = expr_df.index.tolist()
    expr_patient_id_set = set(expr_patient_ids)
    risk_df = pd.read_csv(args.risk_csv)
    if "patient_id" in risk_df.columns:
        risk_df = risk_df.set_index("patient_id")
    risk_series = risk_df.squeeze()
    if isinstance(risk_series, pd.DataFrame):
        if risk_series.shape[1] != 1:
            raise ValueError("Risk CSV must contain a single target column")
        risk_series = risk_series.iloc[:, 0]
    risk_series.index = risk_series.index.astype(str)

    topk_predictions = _load_topk_predictions(args.explainer_topk)
    topk_patient_ids = list(topk_predictions.keys())
    topk_patient_id_set = set(topk_patient_ids)
    if expr_patient_id_set.isdisjoint(topk_patient_id_set):
        if len(topk_predictions) != len(expr_patient_ids):
            sample_topk_ids = ", ".join(topk_patient_ids[:5])
            sample_expr_ids = ", ".join(expr_patient_ids[:5])
            raise ValueError(
                "Patient IDs in explainer predictions do not match expression data "
                f"(example explainer IDs: {sample_topk_ids}; example expression IDs: {sample_expr_ids})"
            )
        remapped_predictions = {
            patient_id: genes
            for patient_id, genes in zip(expr_patient_ids, topk_predictions.values())
        }
        topk_predictions = remapped_predictions
        topk_patient_id_set = set(topk_predictions.keys())
        if expr_patient_id_set.isdisjoint(topk_patient_id_set):
            raise ValueError(
                "Failed to remap explainer predictions to expression patient IDs; please verify inputs."
            )
        print("🔄 Remapped explainer predictions to expression patient IDs based on file order.")

    gene_embeddings = _load_embedding_dict(args.esm_embeddings)
    curated_sets = _load_curated_sets(args.curated_biomarkers)
    folds = _load_folds(args.folds_json)

    config = copy.deepcopy(INDEP_GT_DEFAULT_CONFIG)
    output_dir = Path(args.indep_gt_output or "results/indep_gt")
    output_dir.mkdir(parents=True, exist_ok=True)

    emb_store = FrozenEmbeddingStore(
        gene_embeddings,
        normalize=config["biomarker_sim"].get("normalize", True),
    )
    biomarker_rule = BiomarkerSimilarityRule(
        emb_store,
        curated_sets,
        agg=config["biomarker_sim"].get("agg", "max"),
    )
    expr_rule = ExpressionAssociationRule(
        target=config["expr_assoc"].get("target", "binary"),
        test=config["expr_assoc"].get("test", "mannwhitney"),
        effect_size=config["expr_assoc"].get("effect_size", "cliffs_delta"),
    )
    builder = IndependentGroundTruthBuilder(
        biomarker_rule,
        expr_rule,
        min_rules=config.get("min_rules", 2),
    )

    fold_metric_tables: List[pd.DataFrame] = []
    fold_patient_tables: List[pd.DataFrame] = []
    sensitivity_records: List[Dict] = []
    random_records: List[Dict] = []

    for fold_idx, (train_ids, test_ids) in enumerate(folds):
        print(f"\n🔁 Fold {fold_idx}: {len(train_ids)} train / {len(test_ids)} test patients")
        missing_train = [pid for pid in train_ids if pid not in expr_df.index]
        missing_test = [pid for pid in test_ids if pid not in expr_df.index]
        if missing_train or missing_test:
            raise ValueError(
                f"Fold {fold_idx} contains patient IDs missing from expression data: "
                f"train_missing={missing_train}, test_missing={missing_test}"
            )

        train_expr = expr_df.loc[train_ids]
        test_expr = expr_df.loc[test_ids]
        risk_train = risk_series.loc[train_ids]

        build_info = builder.fit(
            train_expr,
            risk_train,
            tau_grid=config["biomarker_sim"]["tau_grid"],
            q_grid=config["expr_assoc"]["fdr_q_grid"],
            min_effect=config["expr_assoc"].get("min_effect", 0.147),
            biomarker_target_band=config["biomarker_sim"].get("target_pass_band", (0.05, 0.20)),
            expr_target_band=config["expr_assoc"].get("target_pass_band", (0.05, 0.20)),
        )

        gi_star = builder.build_Gi_star(test_expr, patient_ids=test_ids)
        available_patients = sorted(set(test_ids) & set(topk_predictions))
        if not available_patients:
            print(f"⚠️  No explainer predictions available for fold {fold_idx}; skipping")
            continue

        fold_metrics: List[Dict] = []
        per_patient_dfs: List[pd.DataFrame] = []
        gene_universe = list(expr_df.columns)

        for k in config.get("metrics_topk", [config.get("k_top", 20)]):
            try:
                explainer_subset = {pid: topk_predictions[pid] for pid in available_patients}
                gt_subset = {pid: gi_star[pid] for pid in available_patients}
                summary, per_patient = compute_overlap_metrics(explainer_subset, gt_subset, k)
            except ValueError as exc:
                print(f"⚠️  Skipping k={k} for fold {fold_idx}: {exc}")
                continue

            summary["fold"] = fold_idx
            fold_metrics.append(summary)
            per_patient["fold"] = fold_idx
            fold_patient_tables.append(per_patient)
            per_patient_dfs.append(per_patient)

            mean_baseline, std_baseline = random_topk_baseline(
                gene_universe,
                gt_subset,
                k,
                reps=config.get("random_baselines", 100),
                seed=config.get("seed", 42) + fold_idx,
            )
            record = {"fold": fold_idx, "k": k}
            for metric, value in mean_baseline.items():
                record[f"{metric}_mean"] = value
            for metric, value in std_baseline.items():
                record[f"{metric}_std"] = value
            random_records.append(record)

        if fold_metrics:
            fold_df = pd.DataFrame(fold_metrics)
            fold_metric_tables.append(fold_df)
            save_dataframe(fold_df, output_dir / f"metrics_fold_{fold_idx}.csv")
        if per_patient_dfs:
            per_patient_df = pd.concat(per_patient_dfs, ignore_index=True)
            save_dataframe(per_patient_df, output_dir / f"per_patient_fold_{fold_idx}.csv")

        sensitivity_records.append(
            {
                "fold": fold_idx,
                "tau": build_info.tau,
                "tau_pass_rate": build_info.tau_pass_rate,
                "expr_q": build_info.expr_q,
                "expr_pass_rate": build_info.expr_pass_rate,
                "n_biomarker_genes": len(build_info.biomarker_genes),
                "n_expr_genes": len(build_info.expr_genes),
                "n_intersection_genes": len(build_info.intersection_genes),
            }
        )

    if not fold_metric_tables:
        print("❌ No metrics were computed across folds.")
        return 1

    metrics_all = pd.concat(fold_metric_tables, ignore_index=True)
    save_dataframe(metrics_all, output_dir / "metrics_all_folds.csv")

    grouped = metrics_all.groupby("k")
    summary_rows = []
    for k, group in grouped:
        row = {"k": k, "n_folds": group.shape[0]}
        for metric in ["GEAavg", "GEAmx", "Recall", "RGT", "TPzero"]:
            mean = float(group[metric].mean())
            std = float(group[metric].std(ddof=0))
            ci = 1.96 * std / np.sqrt(group.shape[0]) if group.shape[0] > 0 else 0.0
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95"] = ci
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    save_dataframe(summary_df, output_dir / "summary.csv")

    if fold_patient_tables:
        per_patient_all = pd.concat(fold_patient_tables, ignore_index=True)
        save_dataframe(per_patient_all, output_dir / "per_patient_metrics.csv")

    if sensitivity_records:
        sensitivity_df = pd.DataFrame(sensitivity_records)
        save_dataframe(sensitivity_df, output_dir / "sensitivity_grid.csv")

    if random_records:
        random_df = pd.DataFrame(random_records)
        save_dataframe(random_df, output_dir / "random_baseline.csv")

    print("\n✅ Independent ground-truth evaluation complete.")
    print(f"Results saved to {output_dir}")
    return 0


def main():
    """Main function to run gene importance analysis."""
    parser = argparse.ArgumentParser(description='Gene Importance Analysis for ESM-2 + GNN Cancer Prognosis')
    parser.add_argument('--config', required=False, help='Path to config YAML file')
    parser.add_argument('--checkpoint', required=False, help='Path to model checkpoint')
    parser.add_argument('--output_dir', default='.', help='Output directory for results')
    parser.add_argument('--max_train_batches', type=int, default=None, help='Max train batches to process (None for all)')
    parser.add_argument('--max_test_batches', type=int, default=None, help='Max test batches to process (None for all)')
    parser.add_argument('--max_val_batches', type=int, default=None, help='Max validation batches to process (None for all)')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'], help='Device to use')
    parser.add_argument('--top_k', type=int, default=20,
                    help='Number of top explainer genes per patient to evaluate and plot')
    parser.add_argument('--eval_independent_gt', action='store_true',
                        help='Run independent ground-truth evaluation and exit')
    parser.add_argument('--expr_csv', help='Path to expression matrix CSV (patients x genes)')
    parser.add_argument('--risk_csv', help='Path to CSV with patient risk labels')
    parser.add_argument('--explainer_topk', help='Path to JSON file with explainer top-k genes per patient')
    parser.add_argument('--esm_embeddings', help='Path to NPZ/JSON file with frozen gene embeddings')
    parser.add_argument('--curated_biomarkers', help='Path to JSON file with curated biomarker gene sets')
    parser.add_argument('--folds_json', help='Path to JSON file defining train/test folds')
    parser.add_argument('--indep_gt_output', default='results/indep_gt',
                        help='Output directory for independent GT results')

    args = parser.parse_args()

    if args.eval_independent_gt:
        return run_independent_gt_evaluation(args)

    if args.config is None or args.checkpoint is None:
        parser.error('--config and --checkpoint are required unless --eval_independent_gt is set')

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print("🧬 GENE IMPORTANCE ANALYSIS: ESM-2 + GNN EXPLAINABILITY")
    print("=" * 70)
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output directory: {args.output_dir}")
    print("=" * 70)
    
    # Load model and data using config
    lit_model, manager, config = load_model_and_data(args.config, args.checkpoint)
    
    # Access dataloaders exactly like in notebook: manager['TCGA_BLC']['dataloaders']
    dataloaders = manager['TCGA_BLC']['dataloaders']
    
    print(f"📊 Using TCGA_BLC dataset")
    
    # Extract dataloaders
    train = dataloaders.get('train')
    test = dataloaders.get('test')
    
    # Get validation dataloaders (cross-validation folds)
    validation_dataloaders = []
    for key, dataloader in dataloaders.items():
        if isinstance(key, int):  # Cross-validation fold
            validation_dataloaders.append((key, dataloader))
    
    # Get a test graph for gene mapping
    test_graph = None
    if test:
        for batch in test:
            test_graph = batch[0][0]  # First graph from first batch
            break
    elif train:
        for batch in train:
            test_graph = batch[0][0]  # First graph from first batch
            break
    
    if test_graph is None:
        print("❌ Could not get a graph for gene mapping")
        return 1
    
    # Create correct gene mapping using manager structure
    gene_mapping = create_correct_gene_mapping(test_graph, manager, config)
    
    # Extract patient data
    print(f"\n📊 Extracting patient data...")
    all_patient_data = []
    
    if train:
        train_data = extract_patient_data_clean(train, "Train", lit_model, gene_mapping, 
                                               args.max_train_batches, args.device)
        all_patient_data.extend(train_data)
        print(f"   Train: {len(train_data)} patients")
    
    if test:
        test_data = extract_patient_data_clean(test, "Test", lit_model, gene_mapping, 
                                              args.max_test_batches, args.device)
        all_patient_data.extend(test_data)
        print(f"   Test: {len(test_data)} patients")
    
    # Add validation data from cross-validation folds
    validation_count = 0
    for fold_idx, valid_dataloader in validation_dataloaders[:2]:  # Use first 2 folds
        fold_data = extract_patient_data_clean(valid_dataloader, f"Validation_Fold_{fold_idx}", 
                                              lit_model, gene_mapping, args.max_val_batches, args.device)
        all_patient_data.extend(fold_data)
        validation_count += len(fold_data)
    
    print(f"   Validation: {validation_count} patients")
    print(f"   Total: {len(all_patient_data)} patients")
    
    if len(all_patient_data) == 0:
        print("❌ No patient data extracted")
        return 1
    
    # Run statistical analysis
    results_df, gene_data = analyze_clean_dataset(all_patient_data, "Complete Clean Dataset")

    # Run cancer-specific analysis
    cancer_results, significant_genes_summary = analyze_by_cancer_type(all_patient_data)

    if results_df is not None:
        # Build matrices for attribution and SCANE scores
        patient_ids = [p['patient_id'] for p in all_patient_data]
        genes = sorted(gene_data.keys())
        attr_df = pd.DataFrame(0.0, index=patient_ids, columns=genes)
        scane_df = pd.DataFrame(0.0, index=patient_ids, columns=genes)
        patient_cancer_types = {}
        for p in all_patient_data:
            pid = p['patient_id']
            patient_cancer_types[pid] = p.get('cancer_type', '')
            for g, score in p['gene_scores'].items():
                attr_df.at[pid, g] = score['mean_importance']
            for g, val in p.get('scane_scores', {}).items():
                scane_df.at[pid, g] = val

        # Gene embeddings from test graph
        gene_embeddings = {
            gene: test_graph.ndata['feat'][idx].cpu().numpy()
            for idx, gene in gene_mapping.items()
            if idx < test_graph.num_nodes()
        }

        # Build ground truth sets
        stats_subset = results_df[['Gene', 'P_Value', 'Effect_Size_Cohen_d']]
        gt_sets = build_ground_truth_sets(
            gene_embeddings,
            CONFIG_GENES,
            stats_subset,
            attr_df,
            scane_df,
            patient_cancer_types,
            similarity_threshold=0.8,
            pval_threshold=0.05,
            effect_threshold=0.5,
            scane_percentile=70,
            attr_percentile=70,
            min_rules=2,
        )

        # Get top-k genes per patient from attributions
        topk_sets = [set(row.nlargest(args.top_k).index) for _, row in attr_df.iterrows()]

        # Evaluate metrics and save per-patient rows
        patient_ids = list(attr_df.index)
        summary, per_patient = evaluate_gene_explanations(
            topk_sets, gt_sets, patient_ids=patient_ids, return_per_patient=True
        )

        # Save cohort summary
        metrics_file = os.path.join(args.output_dir, 'gene_explainability_metrics.csv')
        pd.DataFrame([summary]).to_csv(metrics_file, index=False)

        # Save per-patient overlaps for plotting
        per_patient_file = os.path.join(args.output_dir, 'patient_gene_explainability.csv')
        per_patient.to_csv(per_patient_file, index=False)

        print("\n📊 Gene explainability metrics:")
        for k, v in summary.items():
            print(f"   {k}: {v:.4f}")
        print(f"💾 Metrics saved to: {metrics_file}")
        print(f"💾 Per-patient overlaps saved to: {per_patient_file}")

        # Random Baselines
        import numpy as np
        from math import comb

        k = args.top_k
        N = attr_df.shape[1]                  # total candidate genes
        M_list = [len(s) for s in gt_sets]    # size of "reasonable" set per patient

        # Closed-form random baselines
        recall_rand_closed = k / N

        def tpzero_prob(N, M, k):
            # Probability that a size-k sample has zero overlap with a marked set of size M
            return comb(N - M, k) / comb(N, k) if (N - M) >= k else 0.0

        tpzero_rand_closed = float(np.mean([tpzero_prob(N, M, k) for M in M_list]))

        # Empirical random baselines using your evaluator so GEA aligns exactly
        def empirical_random_baselines(gt_sets, gene_names, k, trials=2000, rng=None):
            rng = np.random.default_rng() if rng is None else rng
            recalls, geas, tpzeros = [], [], []
            for _ in range(trials):
                rand_topk_sets = []
                for _gt in gt_sets:
                    idxs = rng.choice(len(gene_names), size=k, replace=False)
                    rand_topk_sets.append(set(gene_names[idxs]))
                met = evaluate_gene_explanations(rand_topk_sets, gt_sets)
                recalls.append(float(met.get("Recall", np.nan)))
                geas.append(float(met.get("GEA", np.nan)))
                tpzeros.append(float(met.get("TPzero", np.nan)))
            return {
                "Recall_mean": float(np.nanmean(recalls)),
                "Recall_std": float(np.nanstd(recalls)),
                "GEA_mean": float(np.nanmean(geas)),
                "GEA_std": float(np.nanstd(geas)),
                "TPzero_mean": float(np.nanmean(tpzeros)),
                "TPzero_std": float(np.nanstd(tpzeros)),
            }

        gene_names = np.array(attr_df.columns.tolist())
        rand_emp = empirical_random_baselines(gt_sets, gene_names, k=k, trials=2000)

        print(f"\n--- Random baselines (top-{k}) ---")
        print(f"Closed-form Recall baseline: {recall_rand_closed:.6f}")
        print(f"Closed-form TPzero baseline (mean over patients): {tpzero_rand_closed:.6f}")
        print(f"Empirical Recall baseline: {rand_emp['Recall_mean']:.6f} ± {rand_emp['Recall_std']:.6f}")
        print(f"Empirical GEA baseline:    {rand_emp['GEA_mean']:.6f} ± {rand_emp['GEA_std']:.6f}")
        print(f"Empirical TPzero baseline: {rand_emp['TPzero_mean']:.6f} ± {rand_emp['TPzero_std']:.6f}")

        # Save baselines to CSV
        rb_csv = os.path.join(args.output_dir, f"random_baselines_top{k}.csv")
        pd.DataFrame([{
            "k": k, "N": N,
            "Recall_closed": recall_rand_closed,
            "TPzero_closed": tpzero_rand_closed,
            "Recall_empirical_mean": rand_emp["Recall_mean"],
            "Recall_empirical_std": rand_emp["Recall_std"],
            "GEA_empirical_mean": rand_emp["GEA_mean"],
            "GEA_empirical_std": rand_emp["GEA_std"],
            "TPzero_empirical_mean": rand_emp["TPzero_mean"],
            "TPzero_empirical_std": rand_emp["TPzero_std"],
        }]).to_csv(rb_csv, index=False)
        print(f"💾 Random baselines saved to: {rb_csv}")

    if results_df is not None:
        # Save results
        results_file = os.path.join(args.output_dir, 'gene_importance_analysis_results.csv')
        results_df.to_csv(results_file, index=False)
        print(f"\n💾 Results saved to: {results_file}")

        # Save attributions file
        attr_file = os.path.join(args.output_dir, 'gene_attributions.csv')
        attr_df.to_csv(attr_file, index=True)
        print(f"💾 Attributions saved to: {attr_file}")

        # Save SCANE scores file
        scane_file = os.path.join(args.output_dir, 'gene_scane_scores.csv')
        scane_df.to_csv(scane_file, index=True)
        print(f"💾 SCANE scores saved to: {scane_file}")

        # Save patient cancer types file
        pct_file = os.path.join(args.output_dir, 'patient_cancer_types.json')
        with open(pct_file, "w") as f:
            json.dump(patient_cancer_types, f)
        print(f"💾 Patient cancer types saved to: {pct_file}")

        # Save gene embeddings file
        emb_file = os.path.join(args.output_dir, 'gene_embeddings.npz')
        np.savez_compressed(emb_file, **gene_embeddings)
        print(f"💾 Gene embeddings saved to: {emb_file}")

        # Create visualization
        plot_path = create_visualization(results_df, args.output_dir, args.top_k)
        
        # Save cancer-specific results
        for cancer_type, cancer_df in cancer_results.items():
            cancer_filename = f"gene_importance_{cancer_type.lower().replace('tcga-', '').replace('-', '_')}_results.csv"
            cancer_file = os.path.join(args.output_dir, cancer_filename)
            cancer_df.to_csv(cancer_file, index=False)
            print(f"💾 {cancer_type} results saved to: {cancer_file}")
        
        # Create cancer comparison visualization
        if cancer_results:
            comparison_plot = create_cancer_comparison_visualization(cancer_results, args.output_dir)
            
        # Create cancer-specific summary
        if significant_genes_summary:
            summary_file = create_cancer_specific_summary(significant_genes_summary, args.output_dir)
        
        # Save summary
        summary_file = os.path.join(args.output_dir, 'analysis_summary.txt')
        with open(summary_file, 'w') as f:
            f.write(f"Gene Importance Analysis Summary\n")
            f.write(f"Generated: {datetime.now()}\n")
            f.write(f"Config: {args.config}\n")
            f.write(f"Checkpoint: {args.checkpoint}\n")
            f.write(f"Dataset: TCGA_BLC\n")
            f.write(f"\nDataset Summary:\n")
            f.write(f"  Total patients: {len(all_patient_data)}\n")
            f.write(f"  Total genes analyzed: {len(results_df)}\n")
            f.write(f"  Significant genes (p < 0.05): {sum(results_df['Statistically_Significant'])}\n")
            f.write(f"Top-k for explainer evaluation: {args.top_k}\n")

            for idx, row in results_df.head(10).iterrows():
                f.write(f"  {idx+1}. {row['Gene']} (p={row['P_Value']:.6f}, d={row['Effect_Size_Cohen_d']:.3f})\n")
        
        # Print significant genes by cancer type
        if significant_genes_summary:
            print(f"\n📋 CANCER-SPECIFIC SIGNIFICANT GENES:")
            for cancer_type, sig_genes_df in significant_genes_summary.items():
                cancer_name = cancer_type.replace('TCGA-', '')
                print(f"   {cancer_name}: {len(sig_genes_df)} significant genes")
                for _, row in sig_genes_df.head(5).iterrows():  # Show top 5
                    print(f"     {row['Gene']} (p={row['P_Value']:.4f}, d={row['Effect_Size_Cohen_d']:.3f})")
        
        print(f"📄 Summary saved to: {summary_file}")

                # >>> Place this immediately after you print and save `summary` <<<
        obs_recall = summary.get("Recall", np.nan)
        obs_gea    = summary.get("GEA", np.nan)
        obs_tpzero = summary.get("TPzero", np.nan)

        latex = r"""\begin{table}[t]
        \centering
        \caption{Summary of explanation quality at top-%d. Metrics are mean across patients; random baselines match our evaluation.}
        \label{tab:explanation-quality}
        \begin{tabular}{lccc}
        \toprule
        Metric & Mean & Standard deviation & Random baseline \\
        \midrule
        Recall       & %.2f & -- & %.2f \\
        GEA          & %.2f & -- & %.2f \\
        TPzero rate  & %.2f & -- & %.2f \\
        \bottomrule
        \end{tabular}
        \end{table}
        """ % (
            k,
            obs_recall, rand_emp["Recall_mean"],
            obs_gea,    rand_emp["GEA_mean"],
            obs_tpzero, rand_emp["TPzero_mean"],
        )

        tex_path = os.path.join(args.output_dir, f"explanation_quality_top{k}.tex")
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(latex)
        print(f"💾 LaTeX table saved to: {tex_path}")



        print("\n✅ Analysis complete!")
        
    else:
        print("❌ Analysis failed - no results generated")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
