"""
Data Loader Module for UA-CLF Framework

This module handles loading and initial processing of benchmark datasets:
- NASA93: NASA software cost estimation dataset
- ISBSG: International Software Benchmarking Standards Group
- Desharnais: 81 software development projects

The datasets are publicly available and commonly used in software cost estimation research.
"""

import os
import logging
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Handles loading of benchmark software cost estimation datasets.
    
    Supports NASA93, ISBSG, and Desharnais datasets with automatic
    format detection and standardization.
    
    Attributes:
        data_path: Path to the raw data directory
        datasets: Dictionary of loaded datasets
    """
    
    # Dataset schemas defining expected columns and types
    DATASET_SCHEMAS = {
        'nasa93': {
            'columns': [
                'project_id', 'project_name', 'cat2', 'forg', 'center', 'year',
                'mode', 'rely', 'data', 'cplx', 'time', 'stor', 'virt', 'turn',
                'acap', 'aexp', 'pcap', 'vexp', 'lexp', 'modp', 'tool', 'sced',
                'loc', 'actual_effort'
            ],
            'target': 'actual_effort',
            'size_column': 'loc',
            'effort_column': 'actual_effort'
        },
        'desharnais': {
            'columns': [
                'project_id', 'team_exp', 'manager_exp', 'year_end', 'length',
                'transactions', 'entities', 'points_non_adjust', 'adjustment',
                'points_adjust', 'language', 'effort'
            ],
            'target': 'effort',
            'size_column': 'points_adjust',
            'effort_column': 'effort'
        },
        'isbsg': {
            'columns': [
                'project_id', 'data_quality', 'ufp_rating', 'functional_size',
                'development_type', 'development_platform', 'language_type',
                'primary_language', 'organisation_type', 'business_area',
                'application_type', 'max_team_size', 'normalised_effort'
            ],
            'target': 'normalised_effort',
            'size_column': 'functional_size',
            'effort_column': 'normalised_effort'
        }
    }
    
    def __init__(self, data_path: str = "data/raw"):
        """
        Initialize the DataLoader.
        
        Args:
            data_path: Path to directory containing raw datasets
        """
        self.data_path = Path(data_path)
        self.datasets: Dict[str, pd.DataFrame] = {}
        
        # Create data directory if it doesn't exist
        self.data_path.mkdir(parents=True, exist_ok=True)
        
    def load_dataset(self, dataset_name: str) -> pd.DataFrame:
        """
        Load a specific dataset by name.
        
        Args:
            dataset_name: Name of the dataset ('nasa93', 'desharnais', 'isbsg')
            
        Returns:
            Loaded DataFrame with standardized column names
            
        Raises:
            ValueError: If dataset name is not recognized
            FileNotFoundError: If dataset file is not found
        """
        dataset_name = dataset_name.lower()
        
        if dataset_name not in self.DATASET_SCHEMAS:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. "
                f"Available datasets: {list(self.DATASET_SCHEMAS.keys())}"
            )
        
        # Try to find the dataset file with various extensions
        possible_files = [
            self.data_path / f"{dataset_name}.csv",
            self.data_path / f"{dataset_name}.xlsx",
            self.data_path / f"{dataset_name}.xls",
            self.data_path / f"{dataset_name}.arff"
        ]
        
        dataset_file = None
        for file_path in possible_files:
            if file_path.exists():
                dataset_file = file_path
                break
        
        if dataset_file is None:
            # Generate synthetic data if file not found
            logger.warning(
                f"Dataset file for {dataset_name} not found. "
                "Generating synthetic benchmark data."
            )
            df = self._generate_synthetic_benchmark(dataset_name)
            self.datasets[dataset_name] = df
            return df
        
        # Load based on file extension
        if dataset_file.suffix == '.csv':
            df = pd.read_csv(dataset_file)
        elif dataset_file.suffix in ['.xlsx', '.xls']:
            df = pd.read_excel(dataset_file)
        elif dataset_file.suffix == '.arff':
            df = self._load_arff(dataset_file)
        else:
            raise ValueError(f"Unsupported file format: {dataset_file.suffix}")
        
        # Standardize column names
        df = self._standardize_columns(df, dataset_name)
        
        self.datasets[dataset_name] = df
        logger.info(f"Loaded {dataset_name} dataset with {len(df)} records")
        
        return df
    
    def _load_arff(self, file_path: Path) -> pd.DataFrame:
        """
        Load data from ARFF (Attribute-Relation File Format) file.
        
        Args:
            file_path: Path to the ARFF file
            
        Returns:
            DataFrame containing the data
        """
        data = []
        columns = []
        in_data_section = False
        
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                
                if line.lower().startswith('@attribute'):
                    parts = line.split()
                    columns.append(parts[1])
                elif line.lower().startswith('@data'):
                    in_data_section = True
                elif in_data_section and line and not line.startswith('%'):
                    values = line.split(',')
                    data.append(values)
        
        df = pd.DataFrame(data, columns=columns)
        
        # Convert numeric columns
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
        
        return df
    
    def _standardize_columns(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """
        Standardize column names to a common format.
        
        Args:
            df: Input DataFrame
            dataset_name: Name of the dataset for schema lookup
            
        Returns:
            DataFrame with standardized column names
        """
        # Add project_id if not present
        if 'project_id' not in df.columns:
            df.insert(0, 'project_id', range(1, len(df) + 1))
        
        # Ensure required columns exist
        schema = self.DATASET_SCHEMAS[dataset_name]
        
        # Rename effort column to standard name
        if schema['effort_column'] in df.columns:
            df = df.rename(columns={schema['effort_column']: 'effort'})
        
        # Rename size column to standard name  
        if schema['size_column'] in df.columns:
            df = df.rename(columns={schema['size_column']: 'size'})
            
        return df
    
    def _generate_synthetic_benchmark(self, dataset_name: str) -> pd.DataFrame:
        """
        Generate synthetic benchmark data when actual dataset is unavailable.
        
        This allows the framework to be tested without requiring the actual
        proprietary datasets while maintaining realistic statistical properties.
        
        Args:
            dataset_name: Name of the dataset to simulate
            
        Returns:
            DataFrame with synthetic but realistic data
        """
        np.random.seed(42)  # For reproducibility
        
        if dataset_name == 'nasa93':
            return self._generate_nasa93_synthetic()
        elif dataset_name == 'desharnais':
            return self._generate_desharnais_synthetic()
        elif dataset_name == 'isbsg':
            return self._generate_isbsg_synthetic()
        else:
            raise ValueError(f"Cannot generate synthetic data for: {dataset_name}")
    
    def _generate_nasa93_synthetic(self) -> pd.DataFrame:
        """Generate synthetic NASA93-like data."""
        n_projects = 93
        
        # COCOMO cost drivers (scale: Very Low=1 to Extra High=6)
        cost_drivers = ['rely', 'data', 'cplx', 'time', 'stor', 'virt', 'turn',
                       'acap', 'aexp', 'pcap', 'vexp', 'lexp', 'modp', 'tool', 'sced']
        
        data = {
            'project_id': range(1, n_projects + 1),
            'mode': np.random.choice(['organic', 'semi-detached', 'embedded'], n_projects),
            'size': np.random.lognormal(mean=4.5, sigma=1.2, size=n_projects).astype(int),  # KLOC
        }
        
        # Generate cost drivers
        for driver in cost_drivers:
            data[driver] = np.random.choice([1, 2, 3, 4, 5, 6], n_projects, 
                                           p=[0.05, 0.15, 0.30, 0.30, 0.15, 0.05])
        
        df = pd.DataFrame(data)
        
        # Calculate effort using simplified COCOMO II-like formula
        # Effort = A * (Size)^B * Product(Cost Drivers)
        base_effort = 2.94 * (df['size'] ** 1.1)
        
        # Apply cost driver multipliers (simplified)
        effort_multiplier = np.ones(n_projects)
        for driver in cost_drivers:
            multiplier_map = {1: 0.75, 2: 0.88, 3: 1.0, 4: 1.15, 5: 1.30, 6: 1.50}
            effort_multiplier *= df[driver].map(multiplier_map)
        
        df['effort'] = (base_effort * effort_multiplier * 
                       np.random.uniform(0.8, 1.2, n_projects)).astype(int)
        
        return df
    
    def _generate_desharnais_synthetic(self) -> pd.DataFrame:
        """Generate synthetic Desharnais-like data."""
        n_projects = 81
        
        data = {
            'project_id': range(1, n_projects + 1),
            'team_exp': np.random.randint(1, 5, n_projects),  # Years of experience
            'manager_exp': np.random.randint(1, 8, n_projects),
            'length': np.random.randint(1, 36, n_projects),  # Project length in months
            'transactions': np.random.randint(10, 500, n_projects),
            'entities': np.random.randint(5, 300, n_projects),
            'language': np.random.choice([1, 2, 3], n_projects),  # 1=COBOL, 2=PL/1, 3=Other
        }
        
        df = pd.DataFrame(data)
        
        # Calculate function points (simplified)
        df['points_non_adjust'] = df['transactions'] * 4 + df['entities'] * 7
        df['adjustment'] = np.random.uniform(0.65, 1.35, n_projects)
        df['size'] = (df['points_non_adjust'] * df['adjustment']).astype(int)
        
        # Calculate effort (person-hours)
        productivity = 15 + df['team_exp'] * 2 + df['manager_exp']  # FP per person-month
        df['effort'] = ((df['size'] / productivity) * 160 *  # Convert to hours
                       np.random.uniform(0.8, 1.2, n_projects)).astype(int)
        
        return df
    
    def _generate_isbsg_synthetic(self) -> pd.DataFrame:
        """Generate synthetic ISBSG-like data."""
        n_projects = 150
        
        data = {
            'project_id': range(1, n_projects + 1),
            'data_quality': np.random.choice(['A', 'B', 'C'], n_projects, p=[0.3, 0.5, 0.2]),
            'development_type': np.random.choice(['New', 'Enhancement', 'Re-development'], 
                                                  n_projects, p=[0.4, 0.45, 0.15]),
            'development_platform': np.random.choice(['PC', 'MR', 'MF'], n_projects),
            'language_type': np.random.choice(['3GL', '4GL', 'ApG'], n_projects, p=[0.5, 0.35, 0.15]),
            'max_team_size': np.random.randint(1, 30, n_projects),
            'size': np.random.lognormal(mean=5.5, sigma=1.0, size=n_projects).astype(int),  # FP
        }
        
        df = pd.DataFrame(data)
        
        # Calculate effort based on platform and language
        platform_factor = df['development_platform'].map({'PC': 0.8, 'MR': 1.0, 'MF': 1.3})
        language_factor = df['language_type'].map({'3GL': 1.2, '4GL': 0.9, 'ApG': 0.7})
        dev_type_factor = df['development_type'].map({
            'New': 1.2, 'Enhancement': 1.0, 'Re-development': 0.9
        })
        
        base_effort = df['size'] * 10  # Base hours per FP
        df['effort'] = (base_effort * platform_factor * language_factor * dev_type_factor *
                       np.random.uniform(0.8, 1.2, n_projects)).astype(int)
        
        return df
    
    def load_all_datasets(self) -> Dict[str, pd.DataFrame]:
        """
        Load all available benchmark datasets.
        
        Returns:
            Dictionary mapping dataset names to DataFrames
        """
        for dataset_name in self.DATASET_SCHEMAS.keys():
            try:
                self.load_dataset(dataset_name)
            except Exception as e:
                logger.error(f"Failed to load {dataset_name}: {e}")
        
        return self.datasets
    
    def get_combined_dataset(self) -> pd.DataFrame:
        """
        Combine all loaded datasets into a single DataFrame.
        
        Creates a standardized format with common columns across all datasets.
        
        Returns:
            Combined DataFrame with source dataset indicator
        """
        if not self.datasets:
            self.load_all_datasets()
        
        combined_dfs = []
        
        common_columns = ['project_id', 'size', 'effort']
        
        for name, df in self.datasets.items():
            # Create a new DataFrame with only the columns we need
            subset_data = {}
            
            # Get project_id
            if 'project_id' in df.columns:
                subset_data['project_id'] = f"{name}_" + df['project_id'].astype(str)
            else:
                subset_data['project_id'] = [f"{name}_{i}" for i in range(len(df))]
            
            # Get size
            if 'size' in df.columns:
                subset_data['size'] = df['size'].values
            elif 'loc' in df.columns:
                subset_data['size'] = df['loc'].values
            elif 'functional_size' in df.columns:
                subset_data['size'] = df['functional_size'].values
            else:
                subset_data['size'] = df['effort'].values / 10  # Estimate
            
            # Get effort
            if 'effort' in df.columns:
                subset_data['effort'] = df['effort'].values
            elif 'actual_effort' in df.columns:
                subset_data['effort'] = df['actual_effort'].values
            else:
                subset_data['effort'] = [100] * len(df)  # Default
            
            subset = pd.DataFrame(subset_data)
            subset['dataset_source'] = name
            combined_dfs.append(subset)
        
        combined = pd.concat(combined_dfs, ignore_index=True)
        logger.info(f"Combined dataset has {len(combined)} total projects")
        
        return combined
    
    def get_dataset_statistics(self, dataset_name: Optional[str] = None) -> Dict:
        """
        Get statistical summary of dataset(s).
        
        Args:
            dataset_name: Specific dataset name, or None for all datasets
            
        Returns:
            Dictionary containing statistical summaries
        """
        if dataset_name:
            datasets = {dataset_name: self.datasets.get(dataset_name)}
        else:
            datasets = self.datasets
        
        stats = {}
        
        for name, df in datasets.items():
            if df is None:
                continue
                
            stats[name] = {
                'n_projects': len(df),
                'columns': list(df.columns),
                'numeric_columns': list(df.select_dtypes(include=[np.number]).columns),
                'categorical_columns': list(df.select_dtypes(include=['object']).columns),
                'missing_values': df.isnull().sum().to_dict(),
                'effort_stats': {
                    'mean': df['effort'].mean() if 'effort' in df.columns else None,
                    'std': df['effort'].std() if 'effort' in df.columns else None,
                    'min': df['effort'].min() if 'effort' in df.columns else None,
                    'max': df['effort'].max() if 'effort' in df.columns else None,
                    'median': df['effort'].median() if 'effort' in df.columns else None,
                },
                'size_stats': {
                    'mean': df['size'].mean() if 'size' in df.columns else None,
                    'std': df['size'].std() if 'size' in df.columns else None,
                    'min': df['size'].min() if 'size' in df.columns else None,
                    'max': df['size'].max() if 'size' in df.columns else None,
                    'median': df['size'].median() if 'size' in df.columns else None,
                }
            }
        
        return stats


if __name__ == "__main__":
    # Test the data loader
    logging.basicConfig(level=logging.INFO)
    
    loader = DataLoader()
    
    # Load all datasets
    datasets = loader.load_all_datasets()
    
    # Print statistics
    for name, df in datasets.items():
        print(f"\n{name.upper()} Dataset:")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
        if 'effort' in df.columns:
            print(f"  Effort range: {df['effort'].min()} - {df['effort'].max()}")
    
    # Get combined dataset
    combined = loader.get_combined_dataset()
    print(f"\nCombined dataset shape: {combined.shape}")
