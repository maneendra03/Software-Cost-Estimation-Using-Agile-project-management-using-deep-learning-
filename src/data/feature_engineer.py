"""
Feature Engineering Module for UA-CLF Framework

This module implements feature engineering for temporal sprint-level data,
creating features essential for capturing cost evolution patterns:
- Velocity dynamics (trends, changes)
- Burn rate analysis
- Scope variation tracking
- Cumulative progress features
- Rolling statistics

These engineered features enable the temporal model to learn
sprint-wise cost evolution patterns effectively.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Engineers temporal features for sprint-level cost estimation.
    
    This class transforms raw sprint data into rich feature representations
    that capture:
    - Short-term dynamics (sprint-to-sprint changes)
    - Medium-term trends (rolling windows)
    - Long-term patterns (cumulative features)
    - Cross-feature interactions
    
    Mathematical Foundation:
    -----------------------
    For a project with T sprints, we compute features at each sprint t:
    
    1. Velocity Change: Δv_t = (v_t - v_{t-1}) / v_{t-1}
    2. Rolling Velocity: v̄_t = (1/k) Σ_{i=t-k+1}^{t} v_i
    3. Cumulative Effort: E_t = Σ_{i=1}^{t} e_i
    4. Burn Rate: β_t = e_t / duration
    5. Scope Drift: σ_t = (scope_t - scope_0) / scope_0
    
    Attributes:
        config: Feature engineering configuration
        feature_names: List of engineered feature names
        window_sizes: Window sizes for rolling statistics
    """
    
    # Feature categories for organization
    FEATURE_CATEGORIES = {
        'velocity': ['velocity', 'velocity_change', 'velocity_ma', 'velocity_std', 
                    'velocity_trend', 'velocity_acceleration'],
        'effort': ['planned_effort', 'actual_effort', 'effort_variance',
                  'cumulative_effort', 'cumulative_effort_pct', 'effort_ma',
                  'effort_trend', 'remaining_effort_ratio'],
        'burn_rate': ['burn_rate', 'burn_rate_change', 'burn_rate_ma',
                     'burn_efficiency'],
        'scope': ['scope_change', 'scope_cumulative', 'stories_completed',
                 'stories_remaining', 'backlog_growth_rate', 'completion_rate'],
        'quality': ['defects_found', 'defects_fixed', 'defect_rate',
                   'defect_trend', 'technical_debt', 'debt_growth_rate'],
        'progress': ['sprint_number', 'sprint_progress', 'time_to_completion',
                    'schedule_performance_index'],
        'derived': ['productivity', 'efficiency_ratio', 'risk_score',
                   'stability_index']
    }
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the FeatureEngineer.
        
        Args:
            config: Configuration dictionary with engineering parameters
        """
        self.config = config or self._default_config()
        self.feature_names: List[str] = []
        self.window_sizes = self.config.get('window_sizes', [2, 3, 5])
        
    def _default_config(self) -> Dict:
        """Return default feature engineering configuration."""
        return {
            'window_sizes': [2, 3, 5],  # For rolling statistics
            'lag_periods': [1, 2, 3],   # For lag features
            'include_interactions': True,
            'include_polynomial': False,
            'polynomial_degree': 2,
            'normalize_by_project': True,
        }
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering transformations.
        
        Args:
            df: DataFrame with raw sprint data
            
        Returns:
            DataFrame with engineered features
        """
        logger.info(f"Engineering features for {len(df)} sprint records")
        
        df = df.copy()
        
        # Sort by project and sprint for proper temporal ordering
        df = df.sort_values(['project_id', 'sprint_number']).reset_index(drop=True)
        
        # Apply feature engineering per project
        engineered_dfs = []
        
        for project_id, project_df in df.groupby('project_id'):
            project_features = self._engineer_project_features(project_df.copy())
            engineered_dfs.append(project_features)
        
        result = pd.concat(engineered_dfs, ignore_index=True)
        
        # Add cross-project features if configured
        if self.config.get('include_interactions', True):
            result = self._add_interaction_features(result)
        
        # Store feature names
        self.feature_names = list(result.columns)
        
        logger.info(f"Engineered {len(self.feature_names)} features")
        
        return result
    
    def _engineer_project_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features for a single project's sprints.
        
        Args:
            df: DataFrame with sprints from one project
            
        Returns:
            DataFrame with engineered features
        """
        # Velocity features
        df = self._add_velocity_features(df)
        
        # Effort features
        df = self._add_effort_features(df)
        
        # Burn rate features
        df = self._add_burn_rate_features(df)
        
        # Scope features
        df = self._add_scope_features(df)
        
        # Quality features
        df = self._add_quality_features(df)
        
        # Progress features
        df = self._add_progress_features(df)
        
        # Derived composite features
        df = self._add_derived_features(df)
        
        # Lag features
        df = self._add_lag_features(df)
        
        # Rolling statistics
        df = self._add_rolling_features(df)
        
        return df
    
    def _add_velocity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add velocity-related features."""
        if 'velocity' not in df.columns:
            return df
        
        # Velocity change (rate of change)
        df['velocity_change'] = df['velocity'].pct_change().fillna(0)
        
        # Velocity acceleration (second derivative)
        df['velocity_acceleration'] = df['velocity_change'].diff().fillna(0)
        
        # Normalized velocity (relative to project mean)
        project_mean_velocity = df['velocity'].mean()
        if project_mean_velocity > 0:
            df['velocity_normalized'] = df['velocity'] / project_mean_velocity
        else:
            df['velocity_normalized'] = 1.0
        
        # Velocity stability (coefficient of variation up to this point)
        df['velocity_stability'] = df['velocity'].expanding().apply(
            lambda x: x.std() / x.mean() if x.mean() > 0 else 0
        ).fillna(0)
        
        # Velocity trend (linear slope)
        df['velocity_trend'] = self._compute_rolling_trend(df['velocity'], window=3)
        
        return df
    
    def _add_effort_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add effort-related features."""
        # Effort variance ratio
        if 'planned_effort' in df.columns and 'actual_effort' in df.columns:
            df['effort_variance_ratio'] = np.where(
                df['planned_effort'] > 0,
                (df['actual_effort'] - df['planned_effort']) / df['planned_effort'],
                0
            )
        
        # Cumulative effort percentage
        if 'cumulative_effort' in df.columns:
            total_effort = df['cumulative_effort'].iloc[-1]
            if total_effort > 0:
                df['effort_progress'] = df['cumulative_effort'] / total_effort
            else:
                df['effort_progress'] = 0
        
        # Effort trend
        if 'actual_effort' in df.columns:
            df['effort_trend'] = self._compute_rolling_trend(df['actual_effort'], window=3)
        
        # Remaining effort ratio (actual vs estimated remaining)
        if 'remaining_effort_estimate' in df.columns and 'actual_effort' in df.columns:
            remaining = df['remaining_effort_estimate']
            df['remaining_effort_ratio'] = np.where(
                remaining > 0,
                df['actual_effort'] / remaining,
                0
            )
        
        return df
    
    def _add_burn_rate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add burn rate features."""
        if 'burn_rate' not in df.columns:
            return df
        
        # Burn rate change
        df['burn_rate_change'] = df['burn_rate'].pct_change().fillna(0)
        
        # Average burn rate up to this sprint
        df['burn_rate_avg'] = df['burn_rate'].expanding().mean()
        
        # Burn efficiency (actual vs average)
        df['burn_efficiency'] = np.where(
            df['burn_rate_avg'] > 0,
            df['burn_rate'] / df['burn_rate_avg'],
            1.0
        )
        
        # Burn rate volatility
        df['burn_rate_volatility'] = df['burn_rate'].expanding().std().fillna(0)
        
        return df
    
    def _add_scope_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add scope-related features."""
        # Backlog growth rate
        if 'stories_remaining' in df.columns:
            df['backlog_change'] = df['stories_remaining'].diff().fillna(0)
            
            # Relative backlog change
            df['backlog_growth_rate'] = np.where(
                df['stories_remaining'].shift(1) > 0,
                df['backlog_change'] / df['stories_remaining'].shift(1),
                0
            )
        
        # Completion rate
        if 'stories_completed' in df.columns and 'stories_remaining' in df.columns:
            total_stories = df['stories_completed'].sum() + df['stories_remaining'].iloc[-1]
            if total_stories > 0:
                df['completion_progress'] = df['stories_completed'].cumsum() / total_stories
            else:
                df['completion_progress'] = 0
        
        # Scope creep indicator
        if 'scope_cumulative' in df.columns:
            df['scope_creep_indicator'] = (df['scope_cumulative'] > 0.1).astype(int)
        
        return df
    
    def _add_quality_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add quality-related features."""
        # Defect rate (defects per unit effort)
        if 'defects_found' in df.columns and 'actual_effort' in df.columns:
            df['defect_rate'] = np.where(
                df['actual_effort'] > 0,
                df['defects_found'] / df['actual_effort'] * 100,
                0
            )
        
        # Defect trend
        if 'defects_found' in df.columns:
            df['defect_trend'] = self._compute_rolling_trend(df['defects_found'], window=3)
        
        # Fix rate
        if 'defects_found' in df.columns and 'defects_fixed' in df.columns:
            df['fix_rate'] = np.where(
                df['defects_found'] > 0,
                df['defects_fixed'] / df['defects_found'],
                1.0
            )
        
        # Technical debt growth
        if 'technical_debt' in df.columns:
            df['debt_growth_rate'] = df['technical_debt'].pct_change().fillna(0)
            df['cumulative_debt'] = df['technical_debt'].cumsum()
        
        return df
    
    def _add_progress_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add progress and schedule features."""
        n_sprints = len(df)
        
        if 'sprint_number' in df.columns and 'total_sprints' in df.columns:
            # Time to completion (remaining sprints ratio)
            df['time_to_completion'] = 1 - df['sprint_progress']
            
            # Schedule Performance Index (SPI) - simplified
            planned_progress = df['sprint_number'] / df['total_sprints']
            if 'effort_progress' in df.columns:
                df['schedule_performance_index'] = np.where(
                    planned_progress > 0,
                    df['effort_progress'] / planned_progress,
                    1.0
                )
            else:
                df['schedule_performance_index'] = 1.0
        
        # Sprint position encoding (for capturing positional patterns)
        df['is_early_sprint'] = (df['sprint_progress'] < 0.33).astype(int)
        df['is_late_sprint'] = (df['sprint_progress'] > 0.67).astype(int)
        
        return df
    
    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived composite features."""
        # Productivity (output per unit effort)
        if 'stories_completed' in df.columns and 'actual_effort' in df.columns:
            df['productivity'] = np.where(
                df['actual_effort'] > 0,
                df['stories_completed'] / df['actual_effort'] * 100,
                0
            )
        
        # Efficiency ratio (combining multiple factors)
        efficiency_components = []
        if 'velocity_normalized' in df.columns:
            efficiency_components.append(df['velocity_normalized'])
        if 'burn_efficiency' in df.columns:
            efficiency_components.append(df['burn_efficiency'])
        if 'fix_rate' in df.columns:
            efficiency_components.append(df['fix_rate'])
        
        if efficiency_components:
            df['efficiency_ratio'] = np.mean(efficiency_components, axis=0)
        
        # Risk score (composite risk indicator)
        risk_factors = []
        if 'effort_variance_ratio' in df.columns:
            risk_factors.append(np.abs(df['effort_variance_ratio']))
        if 'scope_cumulative' in df.columns:
            risk_factors.append(np.abs(df['scope_cumulative']))
        if 'defect_rate' in df.columns:
            # Normalize defect rate
            max_defect = df['defect_rate'].max()
            if max_defect > 0:
                risk_factors.append(df['defect_rate'] / max_defect)
        
        if risk_factors:
            df['risk_score'] = np.mean(risk_factors, axis=0)
        else:
            df['risk_score'] = 0
        
        # Stability index (inverse of variability)
        if 'velocity_stability' in df.columns:
            df['stability_index'] = 1 / (1 + df['velocity_stability'])
        
        return df
    
    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lagged versions of key features."""
        lag_columns = ['actual_effort', 'velocity', 'burn_rate', 'defects_found']
        lag_periods = self.config.get('lag_periods', [1, 2])
        
        for col in lag_columns:
            if col not in df.columns:
                continue
            
            for lag in lag_periods:
                df[f'{col}_lag{lag}'] = df[col].shift(lag).fillna(df[col].iloc[0])
        
        return df
    
    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling window statistics."""
        rolling_columns = ['actual_effort', 'velocity', 'burn_rate']
        
        for col in rolling_columns:
            if col not in df.columns:
                continue
            
            for window in self.window_sizes:
                if len(df) >= window:
                    # Rolling mean
                    df[f'{col}_ma{window}'] = df[col].rolling(
                        window=window, min_periods=1
                    ).mean()
                    
                    # Rolling std
                    df[f'{col}_std{window}'] = df[col].rolling(
                        window=window, min_periods=1
                    ).std().fillna(0)
                    
                    # Rolling min/max range
                    rolling_min = df[col].rolling(window=window, min_periods=1).min()
                    rolling_max = df[col].rolling(window=window, min_periods=1).max()
                    df[f'{col}_range{window}'] = rolling_max - rolling_min
        
        return df
    
    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features between key variables."""
        # Velocity-Effort interaction
        if 'velocity' in df.columns and 'actual_effort' in df.columns:
            df['velocity_effort_ratio'] = np.where(
                df['actual_effort'] > 0,
                df['velocity'] / df['actual_effort'],
                0
            )
        
        # Progress-Risk interaction
        if 'sprint_progress' in df.columns and 'risk_score' in df.columns:
            df['progress_risk_interaction'] = df['sprint_progress'] * df['risk_score']
        
        # Scope-Quality interaction
        if 'scope_cumulative' in df.columns and 'defect_rate' in df.columns:
            df['scope_quality_interaction'] = df['scope_cumulative'] * df['defect_rate']
        
        return df
    
    def _compute_rolling_trend(self, series: pd.Series, window: int = 3) -> pd.Series:
        """
        Compute rolling linear trend (slope) for a series.
        
        Args:
            series: Input time series
            window: Window size for trend computation
            
        Returns:
            Series of trend values (slopes)
        """
        def compute_slope(values):
            if len(values) < 2:
                return 0
            x = np.arange(len(values))
            try:
                slope, _ = np.polyfit(x, values, 1)
                return slope
            except:
                return 0
        
        return series.rolling(window=window, min_periods=2).apply(compute_slope).fillna(0)
    
    def create_sequences(self, df: pd.DataFrame, 
                         feature_cols: List[str],
                         target_col: str = 'actual_effort',
                         max_seq_length: int = 15) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Create sequences for temporal modeling from sprint data.
        
        Converts sprint-level data into sequences suitable for LSTM/RNN models.
        Each project becomes a sequence of sprints.
        
        Args:
            df: DataFrame with sprint features
            feature_cols: List of feature column names to include
            target_col: Name of target column
            max_seq_length: Maximum sequence length (pad/truncate to this)
            
        Returns:
            Tuple of (features, targets, masks) as numpy arrays
            - features: (n_projects, max_seq_length, n_features)
            - targets: (n_projects, max_seq_length)
            - masks: (n_projects, max_seq_length) boolean mask for valid timesteps
        """
        logger.info(f"Creating sequences with max length {max_seq_length}")
        
        # Get valid feature columns
        valid_features = [c for c in feature_cols if c in df.columns]
        n_features = len(valid_features)
        
        sequences = []
        targets = []
        masks = []
        project_ids = []
        
        for project_id, group in df.groupby('project_id'):
            # Sort by sprint number
            group = group.sort_values('sprint_number')
            
            # Extract features and target
            X = group[valid_features].values
            y = group[target_col].values if target_col in group.columns else np.zeros(len(group))
            
            seq_length = len(X)
            
            # Pad or truncate
            if seq_length >= max_seq_length:
                # Truncate (keep most recent sprints)
                X_padded = X[-max_seq_length:]
                y_padded = y[-max_seq_length:]
                mask = np.ones(max_seq_length, dtype=bool)
            else:
                # Pad with zeros at the beginning
                X_padded = np.zeros((max_seq_length, n_features))
                y_padded = np.zeros(max_seq_length)
                mask = np.zeros(max_seq_length, dtype=bool)
                
                X_padded[-seq_length:] = X
                y_padded[-seq_length:] = y
                mask[-seq_length:] = True
            
            sequences.append(X_padded)
            targets.append(y_padded)
            masks.append(mask)
            project_ids.append(project_id)
        
        return (
            np.array(sequences, dtype=np.float32),
            np.array(targets, dtype=np.float32),
            np.array(masks, dtype=bool),
            project_ids
        )
    
    def get_feature_list(self, category: Optional[str] = None) -> List[str]:
        """
        Get list of engineered features.
        
        Args:
            category: Optional category filter
            
        Returns:
            List of feature names
        """
        if category and category in self.FEATURE_CATEGORIES:
            return self.FEATURE_CATEGORIES[category]
        
        all_features = []
        for features in self.FEATURE_CATEGORIES.values():
            all_features.extend(features)
        
        return all_features


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create sample sprint data
    np.random.seed(42)
    
    projects = []
    for pid in range(1, 6):
        n_sprints = np.random.randint(5, 12)
        for s in range(1, n_sprints + 1):
            projects.append({
                'project_id': f'P{pid}',
                'sprint_number': s,
                'total_sprints': n_sprints,
                'velocity': 30 + np.random.randn() * 10 + s * 2,
                'planned_effort': 160 + np.random.randn() * 20,
                'actual_effort': 160 + np.random.randn() * 30 + s * 5,
                'burn_rate': 40 + np.random.randn() * 5,
                'scope_change': np.random.uniform(-0.05, 0.1),
                'scope_cumulative': np.random.uniform(0, 0.2),
                'stories_completed': np.random.randint(3, 10),
                'stories_remaining': max(0, 50 - s * 5 + np.random.randint(-5, 5)),
                'defects_found': np.random.randint(0, 8),
                'defects_fixed': np.random.randint(0, 5),
                'technical_debt': s * 10 + np.random.randn() * 5,
                'sprint_progress': s / n_sprints,
            })
    
    df = pd.DataFrame(projects)
    
    # Engineer features
    engineer = FeatureEngineer()
    engineered_df = engineer.engineer_features(df)
    
    print(f"Original columns: {len(df.columns)}")
    print(f"Engineered columns: {len(engineered_df.columns)}")
    print(f"\nNew columns added:")
    new_cols = set(engineered_df.columns) - set(df.columns)
    for col in sorted(new_cols):
        print(f"  - {col}")
    
    # Create sequences
    feature_cols = [c for c in engineered_df.columns 
                   if c not in ['project_id', 'sprint_id', 'actual_effort']]
    
    X, y, masks, pids = engineer.create_sequences(
        engineered_df, 
        feature_cols,
        target_col='actual_effort',
        max_seq_length=10
    )
    
    print(f"\nSequence shapes:")
    print(f"  Features: {X.shape}")
    print(f"  Targets: {y.shape}")
    print(f"  Masks: {masks.shape}")
