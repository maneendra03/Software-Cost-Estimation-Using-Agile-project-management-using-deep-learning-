"""
Data Preprocessor Module for UA-CLF Framework

This module handles all data preprocessing tasks including:
- Missing value imputation
- Numerical normalization/standardization
- Categorical encoding
- Data validation and cleaning

The preprocessing pipeline is designed to be reproducible and 
configurable for different dataset characteristics.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union, Any
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    LabelEncoder, OneHotEncoder
)
from sklearn.impute import SimpleImputer, KNNImputer

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for software cost estimation.
    
    This class provides methods for:
    - Missing value handling with multiple strategies
    - Feature scaling (MinMax, Standard, Robust)
    - Categorical encoding (Label, OneHot)
    - Outlier detection and treatment
    - Data validation
    
    The preprocessor maintains fitted transformers for consistent
    transformation of new data during inference.
    
    Attributes:
        config: Dictionary of preprocessing configuration
        scalers: Dictionary of fitted scaler objects
        encoders: Dictionary of fitted encoder objects
        imputers: Dictionary of fitted imputer objects
        feature_stats: Statistics computed during fitting
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the DataPreprocessor.
        
        Args:
            config: Configuration dictionary with preprocessing parameters
        """
        self.config = config or self._default_config()
        
        self.scalers: Dict[str, Any] = {}
        self.encoders: Dict[str, Any] = {}
        self.imputers: Dict[str, Any] = {}
        self.feature_stats: Dict[str, Dict] = {}
        
        self._is_fitted = False
        
    def _default_config(self) -> Dict:
        """Return default preprocessing configuration."""
        return {
            'missing_value_strategy': 'knn',  # mean, median, mode, knn
            'normalization_method': 'minmax',  # minmax, standard, robust
            'feature_range': (0, 1),
            'categorical_encoding': 'label',  # label, onehot
            'outlier_method': 'iqr',  # iqr, zscore, none
            'outlier_threshold': 1.5,  # For IQR: multiplier, For zscore: threshold
            'knn_imputer_neighbors': 5,
        }
    
    def fit(self, df: pd.DataFrame, 
            numerical_cols: Optional[List[str]] = None,
            categorical_cols: Optional[List[str]] = None,
            target_col: str = 'actual_effort') -> 'DataPreprocessor':
        """
        Fit the preprocessor to the training data.
        
        Args:
            df: Training DataFrame
            numerical_cols: List of numerical column names
            categorical_cols: List of categorical column names
            target_col: Name of the target variable
            
        Returns:
            Self for method chaining
        """
        logger.info("Fitting preprocessor to training data")
        
        # Auto-detect column types if not provided
        if numerical_cols is None:
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if categorical_cols is None:
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Store column information
        self.numerical_cols = [c for c in numerical_cols if c != target_col]
        self.categorical_cols = categorical_cols
        self.target_col = target_col
        
        # Compute and store feature statistics
        self._compute_feature_stats(df)
        
        # Fit imputers
        self._fit_imputers(df)
        
        # Fit scalers for numerical columns
        self._fit_scalers(df)
        
        # Fit encoders for categorical columns
        self._fit_encoders(df)
        
        self._is_fitted = True
        logger.info("Preprocessor fitting complete")
        
        return self
    
    def transform(self, df: pd.DataFrame, 
                  include_target: bool = True) -> pd.DataFrame:
        """
        Transform data using fitted preprocessors.
        
        Args:
            df: DataFrame to transform
            include_target: Whether to include target column in output
            
        Returns:
            Transformed DataFrame
        """
        if not self._is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming")
        
        df = df.copy()
        
        # Handle missing values
        df = self._impute_missing(df)
        
        # Handle outliers
        df = self._handle_outliers(df)
        
        # Encode categorical variables
        df = self._encode_categorical(df)
        
        # Scale numerical features
        df = self._scale_numerical(df)
        
        if not include_target and self.target_col in df.columns:
            df = df.drop(columns=[self.target_col])
        
        return df
    
    def fit_transform(self, df: pd.DataFrame,
                      numerical_cols: Optional[List[str]] = None,
                      categorical_cols: Optional[List[str]] = None,
                      target_col: str = 'actual_effort') -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            df: DataFrame to fit and transform
            numerical_cols: List of numerical column names
            categorical_cols: List of categorical column names
            target_col: Name of the target variable
            
        Returns:
            Transformed DataFrame
        """
        self.fit(df, numerical_cols, categorical_cols, target_col)
        return self.transform(df)
    
    def inverse_transform_target(self, values: np.ndarray) -> np.ndarray:
        """
        Inverse transform target variable predictions.
        
        Args:
            values: Scaled target values
            
        Returns:
            Original scale target values
        """
        if self.target_col not in self.scalers:
            return values
            
        scaler = self.scalers[self.target_col]
        values_2d = values.reshape(-1, 1)
        return scaler.inverse_transform(values_2d).flatten()
    
    def _compute_feature_stats(self, df: pd.DataFrame):
        """Compute and store statistics for all features."""
        self.feature_stats = {}
        
        for col in self.numerical_cols + [self.target_col]:
            if col in df.columns:
                self.feature_stats[col] = {
                    'mean': df[col].mean(),
                    'std': df[col].std(),
                    'min': df[col].min(),
                    'max': df[col].max(),
                    'median': df[col].median(),
                    'q1': df[col].quantile(0.25),
                    'q3': df[col].quantile(0.75),
                    'missing_count': df[col].isnull().sum(),
                    'missing_pct': df[col].isnull().mean() * 100
                }
        
        for col in self.categorical_cols:
            if col in df.columns:
                self.feature_stats[col] = {
                    'unique_values': df[col].nunique(),
                    'mode': df[col].mode().iloc[0] if not df[col].mode().empty else None,
                    'value_counts': df[col].value_counts().to_dict(),
                    'missing_count': df[col].isnull().sum(),
                    'missing_pct': df[col].isnull().mean() * 100
                }
    
    def _fit_imputers(self, df: pd.DataFrame):
        """Fit imputers for missing value handling."""
        strategy = self.config['missing_value_strategy']
        
        # Numerical imputer
        if self.numerical_cols:
            num_cols_present = [c for c in self.numerical_cols if c in df.columns]
            if num_cols_present:
                if strategy == 'knn':
                    self.imputers['numerical'] = KNNImputer(
                        n_neighbors=self.config['knn_imputer_neighbors']
                    )
                elif strategy == 'mean':
                    self.imputers['numerical'] = SimpleImputer(strategy='mean')
                elif strategy == 'median':
                    self.imputers['numerical'] = SimpleImputer(strategy='median')
                else:
                    self.imputers['numerical'] = SimpleImputer(strategy='mean')
                
                self.imputers['numerical'].fit(df[num_cols_present])
        
        # Categorical imputer (mode)
        if self.categorical_cols:
            cat_cols_present = [c for c in self.categorical_cols if c in df.columns]
            if cat_cols_present:
                self.imputers['categorical'] = SimpleImputer(strategy='most_frequent')
                self.imputers['categorical'].fit(df[cat_cols_present])
        
        # Target imputer
        if self.target_col in df.columns:
            self.imputers['target'] = SimpleImputer(strategy='median')
            self.imputers['target'].fit(df[[self.target_col]])
    
    def _fit_scalers(self, df: pd.DataFrame):
        """Fit scalers for numerical normalization."""
        method = self.config['normalization_method']
        
        # Select scaler type
        if method == 'minmax':
            scaler_class = MinMaxScaler
            scaler_kwargs = {'feature_range': self.config['feature_range']}
        elif method == 'standard':
            scaler_class = StandardScaler
            scaler_kwargs = {}
        elif method == 'robust':
            scaler_class = RobustScaler
            scaler_kwargs = {}
        else:
            scaler_class = MinMaxScaler
            scaler_kwargs = {'feature_range': (0, 1)}
        
        # Fit scaler for each numerical column
        for col in self.numerical_cols:
            if col in df.columns:
                self.scalers[col] = scaler_class(**scaler_kwargs)
                self.scalers[col].fit(df[[col]].dropna())
        
        # Fit scaler for target
        if self.target_col in df.columns:
            self.scalers[self.target_col] = scaler_class(**scaler_kwargs)
            self.scalers[self.target_col].fit(df[[self.target_col]].dropna())
    
    def _fit_encoders(self, df: pd.DataFrame):
        """Fit encoders for categorical variables."""
        encoding = self.config['categorical_encoding']
        
        for col in self.categorical_cols:
            if col in df.columns:
                if encoding == 'label':
                    encoder = LabelEncoder()
                    # Handle unknown categories by adding 'unknown' to classes
                    values = df[col].fillna('missing').astype(str)
                    encoder.fit(values)
                    self.encoders[col] = encoder
                elif encoding == 'onehot':
                    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                    values = df[[col]].fillna('missing').astype(str)
                    encoder.fit(values)
                    self.encoders[col] = encoder
    
    def _impute_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted imputers to handle missing values."""
        df = df.copy()
        
        # Impute numerical columns
        if 'numerical' in self.imputers:
            num_cols_present = [c for c in self.numerical_cols if c in df.columns]
            if num_cols_present:
                df[num_cols_present] = self.imputers['numerical'].transform(df[num_cols_present])
        
        # Impute categorical columns
        if 'categorical' in self.imputers:
            cat_cols_present = [c for c in self.categorical_cols if c in df.columns]
            if cat_cols_present:
                df[cat_cols_present] = self.imputers['categorical'].transform(df[cat_cols_present])
        
        # Impute target
        if 'target' in self.imputers and self.target_col in df.columns:
            df[[self.target_col]] = self.imputers['target'].transform(df[[self.target_col]])
        
        return df
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect and handle outliers in numerical features."""
        method = self.config['outlier_method']
        threshold = self.config['outlier_threshold']
        
        if method == 'none':
            return df
        
        df = df.copy()
        
        for col in self.numerical_cols:
            if col not in df.columns:
                continue
            
            if method == 'iqr':
                q1 = self.feature_stats[col]['q1']
                q3 = self.feature_stats[col]['q3']
                iqr = q3 - q1
                lower_bound = q1 - threshold * iqr
                upper_bound = q3 + threshold * iqr
                
                # Clip outliers
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                
            elif method == 'zscore':
                mean = self.feature_stats[col]['mean']
                std = self.feature_stats[col]['std']
                
                if std > 0:
                    z_scores = np.abs((df[col] - mean) / std)
                    outlier_mask = z_scores > threshold
                    
                    # Replace outliers with boundary values
                    df.loc[outlier_mask & (df[col] > mean), col] = mean + threshold * std
                    df.loc[outlier_mask & (df[col] < mean), col] = mean - threshold * std
        
        return df
    
    def _encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply categorical encoding."""
        df = df.copy()
        encoding = self.config['categorical_encoding']
        
        for col in self.categorical_cols:
            if col not in df.columns or col not in self.encoders:
                continue
            
            encoder = self.encoders[col]
            
            if encoding == 'label':
                # Handle unseen categories
                values = df[col].fillna('missing').astype(str)
                
                # Map unseen categories to a default value
                known_classes = set(encoder.classes_)
                values = values.apply(lambda x: x if x in known_classes else encoder.classes_[0])
                
                df[col] = encoder.transform(values)
                
            elif encoding == 'onehot':
                values = df[[col]].fillna('missing').astype(str)
                encoded = encoder.transform(values)
                
                # Create new column names
                new_cols = [f"{col}_{cat}" for cat in encoder.categories_[0]]
                
                # Add encoded columns
                for i, new_col in enumerate(new_cols):
                    df[new_col] = encoded[:, i]
                
                # Drop original column
                df = df.drop(columns=[col])
        
        return df
    
    def _scale_numerical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply numerical scaling."""
        df = df.copy()
        
        for col in self.numerical_cols + [self.target_col]:
            if col in df.columns and col in self.scalers:
                df[col] = self.scalers[col].transform(df[[col]])
        
        return df
    
    def get_feature_importance_data(self, df: pd.DataFrame) -> Dict:
        """
        Extract data for feature importance analysis.
        
        Returns statistics useful for understanding feature distributions
        and their potential predictive value.
        """
        importance_data = {}
        
        for col in self.numerical_cols:
            if col in df.columns and self.target_col in df.columns:
                # Correlation with target
                corr = df[col].corr(df[self.target_col])
                
                importance_data[col] = {
                    'correlation_with_target': corr,
                    'abs_correlation': abs(corr),
                    'variance': df[col].var(),
                    'coefficient_of_variation': df[col].std() / df[col].mean() if df[col].mean() != 0 else 0
                }
        
        return importance_data
    
    def save(self, filepath: str):
        """Save the fitted preprocessor to a file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'config': self.config,
            'scalers': self.scalers,
            'encoders': self.encoders,
            'imputers': self.imputers,
            'feature_stats': self.feature_stats,
            'numerical_cols': self.numerical_cols,
            'categorical_cols': self.categorical_cols,
            'target_col': self.target_col,
            '_is_fitted': self._is_fitted
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        
        logger.info(f"Preprocessor saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'DataPreprocessor':
        """Load a fitted preprocessor from a file."""
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        
        preprocessor = cls(config=state['config'])
        preprocessor.scalers = state['scalers']
        preprocessor.encoders = state['encoders']
        preprocessor.imputers = state['imputers']
        preprocessor.feature_stats = state['feature_stats']
        preprocessor.numerical_cols = state['numerical_cols']
        preprocessor.categorical_cols = state['categorical_cols']
        preprocessor.target_col = state['target_col']
        preprocessor._is_fitted = state['_is_fitted']
        
        logger.info(f"Preprocessor loaded from {filepath}")
        
        return preprocessor
    
    def get_preprocessing_summary(self) -> Dict:
        """Return a summary of the preprocessing configuration and statistics."""
        return {
            'config': self.config,
            'numerical_columns': self.numerical_cols,
            'categorical_columns': self.categorical_cols,
            'target_column': self.target_col,
            'is_fitted': self._is_fitted,
            'feature_statistics': self.feature_stats
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create sample data
    np.random.seed(42)
    n_samples = 100
    
    data = pd.DataFrame({
        'sprint_number': np.random.randint(1, 10, n_samples),
        'velocity': np.random.uniform(20, 80, n_samples),
        'team_size': np.random.randint(3, 15, n_samples),
        'complexity': np.random.choice(['low', 'medium', 'high'], n_samples),
        'language_type': np.random.choice(['3GL', '4GL', 'ApG'], n_samples),
        'actual_effort': np.random.lognormal(5, 1, n_samples)
    })
    
    # Add some missing values
    data.loc[np.random.choice(n_samples, 10), 'velocity'] = np.nan
    data.loc[np.random.choice(n_samples, 5), 'complexity'] = np.nan
    
    # Initialize and fit preprocessor
    preprocessor = DataPreprocessor()
    transformed = preprocessor.fit_transform(
        data,
        numerical_cols=['sprint_number', 'velocity', 'team_size'],
        categorical_cols=['complexity', 'language_type'],
        target_col='actual_effort'
    )
    
    print("Original data shape:", data.shape)
    print("Transformed data shape:", transformed.shape)
    print("\nTransformed columns:", list(transformed.columns))
    print("\nFeature stats:", preprocessor.feature_stats.keys())
