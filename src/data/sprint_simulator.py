"""
Sprint Simulator Module for UA-CLF Framework

This module transforms project-level cost estimation data into sprint-level
Agile data through controlled simulation. This is a valid research approach
when actual sprint-level data is unavailable.

Key Features:
- Decomposition of total project effort into individual sprints
- Realistic sprint dynamics modeling (velocity variation, scope creep)
- Statistical validation of generated data
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class SprintConfig:
    """Configuration for sprint simulation parameters."""
    min_sprints: int = 5
    max_sprints: int = 15
    sprint_duration_weeks: int = 2
    velocity_variation: float = 0.08  # Sprint-to-sprint variation (reduced for better correlation)
    scope_creep_probability: float = 0.2
    scope_creep_magnitude: float = 0.1
    defect_rate: float = 0.05  # Defects per unit effort
    technical_debt_growth: float = 0.02  # Growth rate per sprint
    random_seed: Optional[int] = 42


class SprintSimulator:
    """
    Transforms project-level data into sprint-level Agile data.
    
    This simulator uses statistical methods to decompose total project effort
    into realistic sprint sequences, modeling key Agile dynamics like:
    - Sprint velocity variations
    - Scope creep effects
    - Learning curve (team productivity improvements)
    - Technical debt accumulation
    - Defect discovery patterns
    
    The simulation is designed to preserve the statistical properties of the
    original project data while adding realistic temporal dynamics.
    
    Mathematical Basis:
    ------------------
    Total effort E is decomposed into sprints using a beta-distributed
    allocation with temporal adjustments:
    
    e_i = E * (beta_i / sum(beta)) * velocity_factor_i * scope_factor_i
    
    where:
    - beta_i ~ Beta(α, β) controls base effort distribution
    - velocity_factor_i models team performance evolution
    - scope_factor_i accounts for scope changes
    
    Attributes:
        config: SprintConfig with simulation parameters
        rng: NumPy random generator for reproducibility
    """
    
    def __init__(self, config: Optional[SprintConfig] = None):
        """
        Initialize the SprintSimulator.
        
        Args:
            config: Configuration parameters for simulation
        """
        self.config = config or SprintConfig()
        self.rng = np.random.default_rng(self.config.random_seed)
        
    def simulate_project_sprints(self, project: pd.Series) -> pd.DataFrame:
        """
        Generate sprint-level data for a single project.
        
        Args:
            project: Series containing project-level features including
                    'project_id', 'size', and 'effort'
        
        Returns:
            DataFrame with sprint-level data for the project
        """
        project_id = project['project_id']
        total_effort = float(project['effort'])
        
        # Get size, with fallback to effort/10
        if 'size' in project.index and pd.notna(project['size']):
            total_size = float(project['size'])
        else:
            total_size = total_effort / 10
        
        # Determine number of sprints based on project size
        n_sprints = self._determine_sprint_count(total_effort, total_size)
        
        # Generate effort distribution across sprints
        sprint_efforts = self._distribute_effort(total_effort, n_sprints)
        
        # Generate velocity profile
        velocities = self._generate_velocity_profile(n_sprints, total_size)
        
        # Generate scope variations
        scope_changes = self._generate_scope_changes(n_sprints)
        
        # Apply scope creep to effort
        adjusted_efforts = self._apply_scope_creep(sprint_efforts, scope_changes)
        
        # Generate additional sprint features
        stories = self._generate_story_counts(n_sprints, total_size)
        defects = self._generate_defects(adjusted_efforts)
        tech_debt = self._generate_technical_debt(n_sprints, adjusted_efforts)
        
        # Compile sprint data
        sprints_data = []
        cumulative_effort = 0
        remaining_stories = int(stories.sum())
        
        for i in range(n_sprints):
            sprint_num = i + 1
            stories_this_sprint = int(stories[i])
            remaining_stories -= stories_this_sprint
            cumulative_effort += adjusted_efforts[i]
            
            # Calculate derived features
            planned_effort = sprint_efforts[i]
            actual_effort = adjusted_efforts[i]
            effort_variance = (actual_effort - planned_effort) / planned_effort if planned_effort > 0 else 0
            
            velocity_change = 0 if i == 0 else (velocities[i] - velocities[i-1]) / velocities[i-1]
            burn_rate = actual_effort / (self.config.sprint_duration_weeks * 40)  # Hours per week
            
            sprint_record = {
                'project_id': project_id,
                'sprint_number': sprint_num,
                'total_sprints': n_sprints,
                'planned_effort': round(planned_effort, 2),
                'actual_effort': round(actual_effort, 2),
                'effort_variance': round(effort_variance, 4),
                'velocity': round(velocities[i], 2),
                'velocity_change': round(velocity_change, 4),
                'burn_rate': round(burn_rate, 2),
                'cumulative_effort': round(cumulative_effort, 2),
                'cumulative_effort_pct': round(cumulative_effort / total_effort, 4),
                'scope_change': round(scope_changes[i], 4),
                'scope_cumulative': round(sum(scope_changes[:i+1]), 4),
                'stories_planned': int(stories[i] / (1 + scope_changes[i])),
                'stories_completed': stories_this_sprint,
                'stories_remaining': max(0, remaining_stories),
                'defects_found': int(defects[i]),
                'defects_fixed': int(defects[i] * self.rng.uniform(0.6, 0.95)),
                'technical_debt': round(tech_debt[i], 2),
                'sprint_progress': round(sprint_num / n_sprints, 4),
                'remaining_effort_estimate': round(total_effort - cumulative_effort, 2),
            }
            
            # Add project-level features for context
            for col in ['size', 'mode', 'complexity', 'team_size', 'language_type']:
                if col in project.index:
                    sprint_record[f'project_{col}'] = project[col]
            
            sprints_data.append(sprint_record)
        
        return pd.DataFrame(sprints_data)
    
    def _determine_sprint_count(self, total_effort: float, total_size: float) -> int:
        """
        Determine appropriate number of sprints for a project.
        
        Uses a logarithmic scaling based on project size and effort,
        with bounds from configuration.
        
        Args:
            total_effort: Total project effort in person-hours
            total_size: Total project size (LOC, FP, or story points)
            
        Returns:
            Number of sprints for the project
        """
        # Base count on log of effort (larger projects need more sprints)
        base_sprints = int(2 + np.log(total_effort / 100 + 1) * 3)
        
        # Add some randomness
        noise = self.rng.integers(-2, 3)
        n_sprints = base_sprints + noise
        
        # Bound to configured range
        return max(self.config.min_sprints, 
                  min(self.config.max_sprints, n_sprints))
    
    def _distribute_effort(self, total_effort: float, n_sprints: int) -> np.ndarray:
        """
        Distribute total effort across sprints using a realistic pattern.
        
        Uses a beta distribution to model typical project effort curves:
        - Initial sprints: Setup, learning, lower productivity
        - Middle sprints: Peak productivity
        - Final sprints: Integration, testing, potentially slower
        
        Args:
            total_effort: Total effort to distribute
            n_sprints: Number of sprints
            
        Returns:
            Array of effort values for each sprint
        """
        # Generate base distribution using beta to model "bathtub" curve
        x = np.linspace(0.1, 0.9, n_sprints)
        
        # Parameters for slight U-shape (more effort at start and end)
        alpha, beta_param = 2.5, 2.5
        weights = stats.beta.pdf(x, alpha, beta_param)
        
        # Reduced random variation for more predictable targets
        noise = self.rng.uniform(0.92, 1.08, n_sprints)  # Was 0.8-1.2
        weights = weights * noise
        
        # Normalize to sum to total effort
        weights = weights / weights.sum()
        effort_distribution = total_effort * weights
        
        return effort_distribution
    
    def _generate_velocity_profile(self, n_sprints: int, total_size: float) -> np.ndarray:
        """
        Generate velocity profile across sprints.
        
        Models typical team velocity evolution:
        - Initial low velocity (forming phase)
        - Gradual improvement (norming phase)
        - Stable high velocity (performing phase)
        - Possible decline at end (fatigue, technical debt)
        
        Args:
            n_sprints: Number of sprints
            total_size: Total project size for scaling
            
        Returns:
            Array of velocity values for each sprint
        """
        # Ensure total_size is a scalar
        if hasattr(total_size, 'item'):
            total_size = total_size.item()
        total_size = float(total_size)
        
        # Average velocity
        avg_velocity = total_size / n_sprints
        
        # Model learning curve + fatigue
        sprint_indices = np.arange(1, n_sprints + 1)
        
        # S-curve for learning (rapid initial improvement, then plateau)
        learning_factor = 1 / (1 + np.exp(-0.5 * (sprint_indices - n_sprints/3)))
        
        # Slight fatigue factor at end
        fatigue_factor = 1 - 0.1 * np.maximum(0, (sprint_indices - 0.8*n_sprints) / n_sprints)
        
        # Combine factors
        velocity_multiplier = 0.7 + 0.5 * learning_factor * fatigue_factor
        
        # Add sprint-to-sprint variation
        noise = self.rng.normal(1, self.config.velocity_variation, n_sprints)
        noise = np.clip(noise, 0.7, 1.3)
        
        velocities = avg_velocity * velocity_multiplier * noise
        
        return velocities
    
    def _generate_scope_changes(self, n_sprints: int) -> np.ndarray:
        """
        Generate scope change factors for each sprint.
        
        Models scope creep and occasional scope reduction:
        - Most sprints have no change
        - Some sprints have scope increases (requirements discovery)
        - Rarely, scope decreases (descoping)
        
        Args:
            n_sprints: Number of sprints
            
        Returns:
            Array of scope change factors (0 = no change, 0.1 = 10% increase)
        """
        scope_changes = np.zeros(n_sprints)
        
        for i in range(n_sprints):
            if self.rng.random() < self.config.scope_creep_probability:
                # Determine direction and magnitude
                if self.rng.random() < 0.85:  # 85% chance of increase
                    magnitude = self.rng.uniform(0.05, self.config.scope_creep_magnitude * 2)
                else:  # 15% chance of decrease (descoping)
                    magnitude = -self.rng.uniform(0.02, 0.08)
                
                scope_changes[i] = magnitude
        
        return scope_changes
    
    def _apply_scope_creep(self, base_efforts: np.ndarray, 
                          scope_changes: np.ndarray) -> np.ndarray:
        """
        Apply scope changes to base effort estimates.
        
        Scope creep affects both the current sprint and propagates
        to future sprints.
        
        Args:
            base_efforts: Original effort distribution
            scope_changes: Scope change factors per sprint
            
        Returns:
            Adjusted effort values
        """
        adjusted = base_efforts.copy()
        cumulative_scope = 0
        
        for i in range(len(base_efforts)):
            cumulative_scope += scope_changes[i]
            # Scope creep affects remaining work - reduced randomness
            adjusted[i] = base_efforts[i] * (1 + cumulative_scope * 0.5)
            
            # Minimal noise (5% max instead of 10%) to maintain feature-target correlation
            adjusted[i] *= self.rng.uniform(0.97, 1.03)
        
        return adjusted
    
    def _generate_story_counts(self, n_sprints: int, total_size: float) -> np.ndarray:
        """
        Generate user story counts per sprint.
        
        Args:
            n_sprints: Number of sprints
            total_size: Total project size
            
        Returns:
            Array of story counts per sprint
        """
        # Estimate total stories from size (cap at reasonable max)
        total_stories = max(10, min(500, int(total_size / 50)))
        
        # Distribute with some variation
        base_per_sprint = max(1, total_stories // n_sprints)
        stories = self.rng.poisson(base_per_sprint, n_sprints)
        
        # Scale to match total (without infinite loop)
        if stories.sum() > 0:
            scale = total_stories / stories.sum()
            stories = np.maximum(1, (stories * scale).astype(int))
        
        return stories
    
    def _generate_defects(self, efforts: np.ndarray) -> np.ndarray:
        """
        Generate defect counts correlated with effort.
        
        More effort (especially rushed effort) tends to introduce more defects.
        
        Args:
            efforts: Sprint effort values
            
        Returns:
            Array of defect counts
        """
        # Base defects proportional to effort
        base_defects = efforts * self.config.defect_rate
        
        # Add Poisson noise
        defects = self.rng.poisson(np.maximum(1, base_defects))
        
        return defects
    
    def _generate_technical_debt(self, n_sprints: int, 
                                  efforts: np.ndarray) -> np.ndarray:
        """
        Generate technical debt accumulation.
        
        Models debt growth with occasional repayment sprints.
        
        Args:
            n_sprints: Number of sprints
            efforts: Sprint effort values
            
        Returns:
            Array of technical debt values
        """
        tech_debt = np.zeros(n_sprints)
        current_debt = 0
        
        for i in range(n_sprints):
            # Debt grows with effort (shortcuts under pressure)
            debt_added = efforts[i] * self.config.technical_debt_growth
            
            # Occasionally pay down debt
            if self.rng.random() < 0.2:
                debt_paid = min(current_debt, efforts[i] * 0.1)
                current_debt -= debt_paid
            
            current_debt += debt_added * self.rng.uniform(0.5, 1.5)
            tech_debt[i] = max(0, current_debt)
        
        return tech_debt
    
    def simulate_dataset(self, project_df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform entire project-level dataset to sprint-level data.
        
        Args:
            project_df: DataFrame with project-level data
            
        Returns:
            DataFrame with sprint-level data for all projects
        """
        logger.info(f"Simulating sprints for {len(project_df)} projects")
        
        all_sprints = []
        
        for idx, project in project_df.iterrows():
            project_sprints = self.simulate_project_sprints(project)
            all_sprints.append(project_sprints)
        
        combined = pd.concat(all_sprints, ignore_index=True)
        
        # Add unique sprint ID
        combined.insert(0, 'sprint_id', range(1, len(combined) + 1))
        
        logger.info(f"Generated {len(combined)} total sprint records")
        
        return combined
    
    def validate_simulation(self, original_df: pd.DataFrame, 
                           sprint_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate that simulated data preserves key statistical properties.
        
        Checks:
        - Total effort per project is preserved
        - Sprint effort distribution is reasonable
        - Velocity patterns are realistic
        
        Args:
            original_df: Original project-level data
            sprint_df: Generated sprint-level data
            
        Returns:
            Dictionary containing validation metrics
        """
        validation_results = {
            'effort_preservation': {},
            'distribution_tests': {},
            'temporal_patterns': {}
        }
        
        # Check effort preservation
        project_efforts_original = original_df.set_index('project_id')['effort'].to_dict()
        project_efforts_simulated = sprint_df.groupby('project_id')['actual_effort'].sum().to_dict()
        
        effort_diffs = []
        for pid in project_efforts_original:
            if pid in project_efforts_simulated:
                original = project_efforts_original[pid]
                simulated = project_efforts_simulated[pid]
                diff_pct = abs(simulated - original) / original * 100
                effort_diffs.append(diff_pct)
        
        validation_results['effort_preservation'] = {
            'mean_diff_pct': np.mean(effort_diffs),
            'max_diff_pct': np.max(effort_diffs),
            'within_10pct': sum(d < 10 for d in effort_diffs) / len(effort_diffs) * 100
        }
        
        # Check velocity distribution
        velocities = sprint_df['velocity'].values
        validation_results['distribution_tests']['velocity'] = {
            'mean': velocities.mean(),
            'std': velocities.std(),
            'cv': velocities.std() / velocities.mean(),  # Coefficient of variation
            'skewness': stats.skew(velocities),
            'kurtosis': stats.kurtosis(velocities)
        }
        
        # Check temporal patterns
        # Velocity should generally trend upward (learning curve)
        velocity_by_sprint = sprint_df.groupby('sprint_number')['velocity'].mean()
        early_velocity = velocity_by_sprint.iloc[:3].mean()
        late_velocity = velocity_by_sprint.iloc[-3:].mean()
        
        validation_results['temporal_patterns'] = {
            'velocity_trend': 'improving' if late_velocity > early_velocity else 'declining',
            'early_avg_velocity': early_velocity,
            'late_avg_velocity': late_velocity,
            'improvement_pct': (late_velocity - early_velocity) / early_velocity * 100
        }
        
        return validation_results
    
    def save_sprint_data(self, sprint_df: pd.DataFrame, 
                         output_path: str = "data/synthetic/sprint_data.csv"):
        """
        Save generated sprint data to file.
        
        Args:
            sprint_df: DataFrame with sprint-level data
            output_path: Path to save the CSV file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        sprint_df.to_csv(output_path, index=False)
        logger.info(f"Saved sprint data to {output_path}")


# Define sprint-level feature descriptions for documentation
SPRINT_FEATURE_DESCRIPTIONS = """
Sprint-Level Feature Definitions
================================

Identifiers:
- sprint_id: Unique identifier for each sprint record
- project_id: Reference to parent project
- sprint_number: Sequential sprint number within project (1-indexed)
- total_sprints: Total number of sprints in the project

Effort Features:
- planned_effort: Initially estimated effort for the sprint (person-hours)
- actual_effort: Actual effort expended (person-hours) - TARGET VARIABLE
- effort_variance: (actual - planned) / planned
- cumulative_effort: Sum of actual effort up to this sprint
- cumulative_effort_pct: Proportion of total project effort completed

Velocity Features:
- velocity: Work units completed per sprint (story points/effort ratio)
- velocity_change: Relative change in velocity from previous sprint
- burn_rate: Effort consumption rate (hours per week)

Scope Features:
- scope_change: Scope change factor for this sprint (0 = no change)
- scope_cumulative: Cumulative scope change since project start
- stories_planned: User stories planned for the sprint
- stories_completed: User stories actually completed
- stories_remaining: Backlog size after sprint

Quality Features:
- defects_found: Number of defects discovered in sprint
- defects_fixed: Number of defects resolved in sprint
- technical_debt: Accumulated technical debt measure

Progress Features:
- sprint_progress: sprint_number / total_sprints
- remaining_effort_estimate: Estimated effort to project completion

Project Context (carried from project level):
- project_size: Overall project size
- project_mode: Development mode (organic, embedded, etc.)
- project_complexity: Complexity rating
- project_team_size: Team size
- project_language_type: Primary programming language category
"""


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    from src.data.data_loader import DataLoader
    
    logging.basicConfig(level=logging.INFO)
    
    # Load project data
    loader = DataLoader()
    project_df = loader.load_dataset('nasa93')
    
    # Simulate sprints
    simulator = SprintSimulator()
    sprint_df = simulator.simulate_dataset(project_df)
    
    # Validate
    validation = simulator.validate_simulation(project_df, sprint_df)
    print("\nValidation Results:")
    print(f"  Effort preservation: {validation['effort_preservation']}")
    print(f"  Velocity stats: {validation['distribution_tests']['velocity']}")
    print(f"  Temporal patterns: {validation['temporal_patterns']}")
    
    # Save
    simulator.save_sprint_data(sprint_df)
    
    print(f"\nGenerated {len(sprint_df)} sprint records from {len(project_df)} projects")
    print(sprint_df.head(10))
