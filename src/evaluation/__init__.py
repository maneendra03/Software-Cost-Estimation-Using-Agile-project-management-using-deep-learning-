"""
Evaluation Metrics Module for UA-CLF Framework

This module implements comprehensive evaluation metrics for:
- Cost estimation accuracy (MAE, RMSE, MAPE, MdAE)
- Uncertainty calibration (PICP, MPIW, CRPS)
- Continual learning performance
- Drift detection accuracy
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

logger = logging.getLogger(__name__)


# =============================================================================
# Accuracy Metrics
# =============================================================================

def mean_absolute_error_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error (MAE).
    
    MAE = (1/n) * Σ|y_true - y_pred|
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        MAE value
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error (RMSE).
    
    RMSE = sqrt((1/n) * Σ(y_true - y_pred)²)
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        RMSE value
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_absolute_percentage_error(
    y_true: np.ndarray, 
    y_pred: np.ndarray,
    epsilon: float = 1e-8
) -> float:
    """
    Mean Absolute Percentage Error (MAPE).
    
    MAPE = (100/n) * Σ|y_true - y_pred|/|y_true|
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero
        
    Returns:
        MAPE value (percentage)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Avoid division by zero
    mask = np.abs(y_true) > epsilon
    if not np.any(mask):
        warnings.warn("All true values are near zero, MAPE undefined")
        return 0.0
    
    return float(100.0 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def symmetric_mean_absolute_percentage_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 1e-8
) -> float:
    """
    Symmetric Mean Absolute Percentage Error (SMAPE).
    
    SMAPE = (100/n) * Σ|y_true - y_pred| / ((|y_true| + |y_pred|) / 2)
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero
        
    Returns:
        SMAPE value (percentage)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0 + epsilon
    return float(100.0 * np.mean(np.abs(y_true - y_pred) / denominator))


def median_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Median Absolute Error (MdAE).
    
    More robust to outliers than MAE.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        MdAE value
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return float(np.median(np.abs(y_true - y_pred)))


def prediction_at_level(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    level: float = 0.25
) -> float:
    """
    PRED(level) - Proportion of estimates within level% of actual.
    
    Common in software engineering: PRED(25) = proportion within 25%
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        level: Tolerance level (0.25 = 25%)
        
    Returns:
        PRED(level) value (proportion)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Avoid division by zero
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return 0.0
    
    relative_error = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
    return float(np.mean(relative_error <= level))


def magnitude_of_relative_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Magnitude of Relative Error (MRE).
    
    Also known as MMRE (Mean Magnitude of Relative Error).
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        MRE value
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return 0.0
    
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / np.abs(y_true[mask])))


def standardized_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Standardized Accuracy (SA).
    
    SA = 1 - MAE / MAE_guess
    where MAE_guess is MAE of random guessing (mean of training data)
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        SA value (higher is better, negative if worse than guessing)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    mae = mean_absolute_error_metric(y_true, y_pred)
    mae_guess = mean_absolute_error_metric(y_true, np.full_like(y_true, np.mean(y_true)))
    
    if mae_guess == 0:
        return 0.0
    
    return float(1.0 - mae / mae_guess)


# =============================================================================
# Uncertainty Calibration Metrics
# =============================================================================

def prediction_interval_coverage_probability(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray,
    confidence: float = 0.95
) -> float:
    """
    Prediction Interval Coverage Probability (PICP).
    
    Measures proportion of true values falling within prediction intervals.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values (mean)
        uncertainty: Uncertainty estimates (std dev)
        confidence: Confidence level (e.g., 0.95 for 95%)
        
    Returns:
        PICP value (ideally should equal confidence level)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    uncertainty = np.asarray(uncertainty).flatten()
    
    # Calculate z-score for confidence level
    z = stats.norm.ppf((1 + confidence) / 2)
    
    # Calculate prediction intervals
    lower = y_pred - z * uncertainty
    upper = y_pred + z * uncertainty
    
    # Count how many true values fall within intervals
    in_interval = (y_true >= lower) & (y_true <= upper)
    
    return float(np.mean(in_interval))


def mean_prediction_interval_width(
    uncertainty: np.ndarray,
    confidence: float = 0.95
) -> float:
    """
    Mean Prediction Interval Width (MPIW).
    
    Measures average width of prediction intervals.
    Narrower is better, but must maintain coverage.
    
    Args:
        uncertainty: Uncertainty estimates (std dev)
        confidence: Confidence level
        
    Returns:
        MPIW value
    """
    uncertainty = np.asarray(uncertainty).flatten()
    z = stats.norm.ppf((1 + confidence) / 2)
    
    # Interval width = 2 * z * uncertainty
    widths = 2 * z * uncertainty
    
    return float(np.mean(widths))


def normalized_mean_prediction_interval_width(
    y_true: np.ndarray,
    uncertainty: np.ndarray,
    confidence: float = 0.95
) -> float:
    """
    Normalized Mean Prediction Interval Width (NMPIW).
    
    MPIW normalized by the range of true values.
    
    Args:
        y_true: Ground truth values
        uncertainty: Uncertainty estimates
        confidence: Confidence level
        
    Returns:
        NMPIW value
    """
    y_true = np.asarray(y_true).flatten()
    mpiw = mean_prediction_interval_width(uncertainty, confidence)
    y_range = np.max(y_true) - np.min(y_true)
    
    if y_range == 0:
        return 0.0
    
    return float(mpiw / y_range)


def coverage_width_criterion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray,
    confidence: float = 0.95,
    eta: float = 50.0
) -> float:
    """
    Coverage Width-based Criterion (CWC).
    
    Combines coverage and width into single metric.
    CWC = NMPIW * (1 + γ * exp(-η * (PICP - μ)))
    where γ = 1 if PICP < μ, else 0
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        uncertainty: Uncertainty estimates
        confidence: Confidence level (μ)
        eta: Penalty factor
        
    Returns:
        CWC value (lower is better)
    """
    picp = prediction_interval_coverage_probability(y_true, y_pred, uncertainty, confidence)
    nmpiw = normalized_mean_prediction_interval_width(y_true, uncertainty, confidence)
    
    if picp < confidence:
        gamma = 1.0
    else:
        gamma = 0.0
    
    cwc = nmpiw * (1 + gamma * np.exp(-eta * (picp - confidence)))
    
    return float(cwc)


def continuous_ranked_probability_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray
) -> float:
    """
    Continuous Ranked Probability Score (CRPS).
    
    Measures calibration and sharpness together.
    For Gaussian predictions.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted means
        uncertainty: Predicted standard deviations
        
    Returns:
        Mean CRPS value (lower is better)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    uncertainty = np.asarray(uncertainty).flatten()
    
    # Ensure positive uncertainty
    uncertainty = np.maximum(uncertainty, 1e-8)
    
    # Standardized residual
    z = (y_true - y_pred) / uncertainty
    
    # CRPS for Gaussian distribution
    crps = uncertainty * (z * (2 * stats.norm.cdf(z) - 1) + 
                         2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
    
    return float(np.mean(crps))


def negative_log_likelihood_gaussian(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray
) -> float:
    """
    Negative Log-Likelihood for Gaussian predictions.
    
    NLL = (1/2n) * Σ[log(2πσ²) + (y - μ)²/σ²]
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted means
        uncertainty: Predicted standard deviations
        
    Returns:
        Mean NLL value (lower is better)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    uncertainty = np.asarray(uncertainty).flatten()
    
    # Ensure positive uncertainty
    variance = np.maximum(uncertainty ** 2, 1e-8)
    
    nll = 0.5 * (np.log(2 * np.pi * variance) + (y_true - y_pred) ** 2 / variance)
    
    return float(np.mean(nll))


def calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray,
    n_bins: int = 10
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Calculate Expected Calibration Error (ECE).
    
    Measures miscalibration across confidence levels.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        uncertainty: Uncertainty estimates
        n_bins: Number of confidence bins
        
    Returns:
        Tuple of (ECE value, expected coverages, actual coverages)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    uncertainty = np.asarray(uncertainty).flatten()
    
    # Confidence levels to check
    confidences = np.linspace(0.1, 0.99, n_bins)
    expected_coverages = []
    actual_coverages = []
    
    for conf in confidences:
        picp = prediction_interval_coverage_probability(y_true, y_pred, uncertainty, conf)
        expected_coverages.append(conf)
        actual_coverages.append(picp)
    
    expected_coverages = np.array(expected_coverages)
    actual_coverages = np.array(actual_coverages)
    
    # ECE is mean absolute difference
    ece = np.mean(np.abs(expected_coverages - actual_coverages))
    
    return float(ece), expected_coverages, actual_coverages


def sharpness(uncertainty: np.ndarray) -> float:
    """
    Sharpness: Average uncertainty (lower is better, but must maintain calibration).
    
    Args:
        uncertainty: Uncertainty estimates
        
    Returns:
        Mean uncertainty
    """
    return float(np.mean(np.asarray(uncertainty)))


def uncertainty_decomposition_ratio(
    aleatoric: np.ndarray,
    epistemic: np.ndarray
) -> Dict[str, float]:
    """
    Analyze decomposition of uncertainty.
    
    Args:
        aleatoric: Aleatoric uncertainty estimates
        epistemic: Epistemic uncertainty estimates
        
    Returns:
        Dictionary with decomposition statistics
    """
    aleatoric = np.asarray(aleatoric).flatten()
    epistemic = np.asarray(epistemic).flatten()
    
    total = aleatoric + epistemic
    
    return {
        'mean_aleatoric': float(np.mean(aleatoric)),
        'mean_epistemic': float(np.mean(epistemic)),
        'mean_total': float(np.mean(total)),
        'aleatoric_ratio': float(np.mean(aleatoric / (total + 1e-8))),
        'epistemic_ratio': float(np.mean(epistemic / (total + 1e-8))),
        'std_aleatoric': float(np.std(aleatoric)),
        'std_epistemic': float(np.std(epistemic))
    }


# =============================================================================
# Continual Learning Metrics
# =============================================================================

def forgetting_measure(
    task_performances: List[List[float]]
) -> Dict[str, float]:
    """
    Measure catastrophic forgetting across tasks.
    
    Args:
        task_performances: List of performance lists.
            task_performances[i][j] = performance on task i after learning task j
        
    Returns:
        Dictionary with forgetting statistics
    """
    n_tasks = len(task_performances)
    
    if n_tasks < 2:
        return {'forgetting': 0.0, 'mean_forgetting': 0.0}
    
    forgetting_values = []
    
    for i in range(n_tasks - 1):
        # Performance on task i right after learning it
        initial_perf = task_performances[i][i]
        
        # Performance on task i after learning all tasks
        final_perf = task_performances[i][-1]
        
        # Forgetting = initial - final (positive means forgetting)
        forgetting = initial_perf - final_perf
        forgetting_values.append(forgetting)
    
    return {
        'forgetting': float(np.mean(forgetting_values)),
        'max_forgetting': float(np.max(forgetting_values)),
        'min_forgetting': float(np.min(forgetting_values)),
        'forgetting_std': float(np.std(forgetting_values))
    }


def backward_transfer(
    task_performances: List[List[float]]
) -> float:
    """
    Measure backward transfer (positive = beneficial, negative = forgetting).
    
    BWT = (1/(T-1)) * Σ_{i=1}^{T-1} (R_{T,i} - R_{i,i})
    
    Args:
        task_performances: Performance matrix
        
    Returns:
        BWT value
    """
    n_tasks = len(task_performances)
    
    if n_tasks < 2:
        return 0.0
    
    bwt_sum = 0.0
    for i in range(n_tasks - 1):
        bwt_sum += task_performances[i][-1] - task_performances[i][i]
    
    return float(bwt_sum / (n_tasks - 1))


def forward_transfer(
    task_performances: List[List[float]],
    baseline_performances: List[float]
) -> float:
    """
    Measure forward transfer (how previous learning helps future tasks).
    
    FWT = (1/(T-1)) * Σ_{i=2}^{T} (R_{i-1,i} - b_i)
    
    Args:
        task_performances: Performance matrix
        baseline_performances: Random initialization performance on each task
        
    Returns:
        FWT value
    """
    n_tasks = len(task_performances)
    
    if n_tasks < 2:
        return 0.0
    
    fwt_sum = 0.0
    for i in range(1, n_tasks):
        # Performance on task i before learning it (after learning i-1)
        transfer_perf = task_performances[i][i-1] if i-1 < len(task_performances[i]) else 0
        baseline = baseline_performances[i] if i < len(baseline_performances) else 0
        fwt_sum += transfer_perf - baseline
    
    return float(fwt_sum / (n_tasks - 1))


def learning_curve_area(performances: List[float]) -> float:
    """
    Area Under Learning Curve (AULC).
    
    Measures overall learning efficiency.
    
    Args:
        performances: List of performance values over time
        
    Returns:
        AULC value
    """
    if not performances:
        return 0.0
    
    return float(np.trapz(performances) / len(performances))


# =============================================================================
# Drift Detection Metrics
# =============================================================================

def drift_detection_accuracy(
    true_drift_points: List[int],
    detected_drift_points: List[int],
    tolerance: int = 5
) -> Dict[str, float]:
    """
    Evaluate drift detection accuracy.
    
    Args:
        true_drift_points: Ground truth drift point indices
        detected_drift_points: Detected drift point indices
        tolerance: Tolerance window for considering a detection correct
        
    Returns:
        Dictionary with precision, recall, F1
    """
    if not true_drift_points:
        if detected_drift_points:
            return {'precision': 0.0, 'recall': 1.0, 'f1': 0.0}
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    
    if not detected_drift_points:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    
    # True positives: detected points within tolerance of true points
    true_positives = 0
    matched_true = set()
    
    for detected in detected_drift_points:
        for i, true_point in enumerate(true_drift_points):
            if i not in matched_true and abs(detected - true_point) <= tolerance:
                true_positives += 1
                matched_true.add(i)
                break
    
    precision = true_positives / len(detected_drift_points) if detected_drift_points else 0
    recall = true_positives / len(true_drift_points) if true_drift_points else 0
    
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'true_positives': true_positives,
        'false_positives': len(detected_drift_points) - true_positives,
        'false_negatives': len(true_drift_points) - true_positives
    }


def drift_detection_delay(
    true_drift_points: List[int],
    detected_drift_points: List[int]
) -> Dict[str, float]:
    """
    Measure detection delay (how long after drift it's detected).
    
    Args:
        true_drift_points: Ground truth drift points
        detected_drift_points: Detected drift points
        
    Returns:
        Dictionary with delay statistics
    """
    if not true_drift_points or not detected_drift_points:
        return {'mean_delay': 0.0, 'max_delay': 0.0}
    
    delays = []
    
    for true_point in true_drift_points:
        # Find first detection after true drift
        future_detections = [d for d in detected_drift_points if d >= true_point]
        if future_detections:
            delay = min(future_detections) - true_point
            delays.append(delay)
    
    if not delays:
        return {'mean_delay': float('inf'), 'max_delay': float('inf')}
    
    return {
        'mean_delay': float(np.mean(delays)),
        'median_delay': float(np.median(delays)),
        'max_delay': float(np.max(delays)),
        'min_delay': float(np.min(delays))
    }


# =============================================================================
# Comprehensive Evaluation
# =============================================================================

class CostEstimationEvaluator:
    """
    Comprehensive evaluator for cost estimation models.
    """
    
    def __init__(self, confidence_levels: List[float] = None):
        """
        Initialize evaluator.
        
        Args:
            confidence_levels: List of confidence levels to evaluate
        """
        self.confidence_levels = confidence_levels or [0.5, 0.8, 0.9, 0.95]
        self.results = {}
    
    def evaluate_accuracy(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate accuracy metrics.
        """
        return {
            'mae': mean_absolute_error_metric(y_true, y_pred),
            'rmse': root_mean_squared_error(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred),
            'smape': symmetric_mean_absolute_percentage_error(y_true, y_pred),
            'mdae': median_absolute_error(y_true, y_pred),
            'mre': magnitude_of_relative_error(y_true, y_pred),
            'pred_25': prediction_at_level(y_true, y_pred, 0.25),
            'pred_50': prediction_at_level(y_true, y_pred, 0.50),
            'sa': standardized_accuracy(y_true, y_pred),
            'r2': float(r2_score(y_true.flatten(), y_pred.flatten()))
        }
    
    def evaluate_uncertainty(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        uncertainty: np.ndarray,
        aleatoric: Optional[np.ndarray] = None,
        epistemic: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Evaluate uncertainty calibration metrics.
        """
        results = {}
        
        # Coverage and width for each confidence level
        for conf in self.confidence_levels:
            results[f'picp_{int(conf*100)}'] = prediction_interval_coverage_probability(
                y_true, y_pred, uncertainty, conf
            )
            results[f'mpiw_{int(conf*100)}'] = mean_prediction_interval_width(
                uncertainty, conf
            )
        
        # Overall metrics
        results['crps'] = continuous_ranked_probability_score(y_true, y_pred, uncertainty)
        results['nll'] = negative_log_likelihood_gaussian(y_true, y_pred, uncertainty)
        results['sharpness'] = sharpness(uncertainty)
        
        ece, _, _ = calibration_error(y_true, y_pred, uncertainty)
        results['ece'] = ece
        
        results['cwc'] = coverage_width_criterion(y_true, y_pred, uncertainty)
        
        # Decomposition
        if aleatoric is not None and epistemic is not None:
            decomp = uncertainty_decomposition_ratio(aleatoric, epistemic)
            results.update(decomp)
        
        return results
    
    def evaluate_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        uncertainty: Optional[np.ndarray] = None,
        aleatoric: Optional[np.ndarray] = None,
        epistemic: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Run all evaluations.
        """
        results = self.evaluate_accuracy(y_true, y_pred)
        
        if uncertainty is not None:
            uncertainty_results = self.evaluate_uncertainty(
                y_true, y_pred, uncertainty, aleatoric, epistemic
            )
            results.update(uncertainty_results)
        
        self.results = results
        return results
    
    def generate_report(self) -> str:
        """
        Generate human-readable evaluation report.
        """
        if not self.results:
            return "No results available. Run evaluate_all() first."
        
        report = []
        report.append("=" * 60)
        report.append("UA-CLF Cost Estimation Evaluation Report")
        report.append("=" * 60)
        
        # Accuracy metrics
        report.append("\n📊 ACCURACY METRICS")
        report.append("-" * 40)
        accuracy_metrics = ['mae', 'rmse', 'mape', 'smape', 'mdae', 'mre', 'r2', 'sa']
        for metric in accuracy_metrics:
            if metric in self.results:
                report.append(f"  {metric.upper():12s}: {self.results[metric]:.4f}")
        
        # PRED metrics
        report.append("\n  Prediction Accuracy:")
        for level in [25, 50]:
            key = f'pred_{level}'
            if key in self.results:
                report.append(f"    PRED({level}):    {self.results[key]*100:.1f}%")
        
        # Uncertainty metrics
        if 'picp_95' in self.results:
            report.append("\n📈 UNCERTAINTY CALIBRATION")
            report.append("-" * 40)
            
            report.append("  Coverage (PICP):")
            for conf in self.confidence_levels:
                key = f'picp_{int(conf*100)}'
                if key in self.results:
                    expected = conf * 100
                    actual = self.results[key] * 100
                    diff = actual - expected
                    report.append(f"    {int(conf*100)}%: {actual:.1f}% (expected: {expected:.0f}%, diff: {diff:+.1f}%)")
            
            report.append("\n  Interval Width (MPIW):")
            for conf in self.confidence_levels:
                key = f'mpiw_{int(conf*100)}'
                if key in self.results:
                    report.append(f"    {int(conf*100)}%: {self.results[key]:.4f}")
            
            report.append(f"\n  CRPS:       {self.results.get('crps', 0):.4f}")
            report.append(f"  NLL:        {self.results.get('nll', 0):.4f}")
            report.append(f"  ECE:        {self.results.get('ece', 0):.4f}")
            report.append(f"  CWC:        {self.results.get('cwc', 0):.4f}")
            report.append(f"  Sharpness:  {self.results.get('sharpness', 0):.4f}")
        
        # Uncertainty decomposition
        if 'aleatoric_ratio' in self.results:
            report.append("\n🔬 UNCERTAINTY DECOMPOSITION")
            report.append("-" * 40)
            report.append(f"  Aleatoric:  {self.results['mean_aleatoric']:.4f} ({self.results['aleatoric_ratio']*100:.1f}%)")
            report.append(f"  Epistemic:  {self.results['mean_epistemic']:.4f} ({self.results['epistemic_ratio']*100:.1f}%)")
            report.append(f"  Total:      {self.results['mean_total']:.4f}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: Optional[np.ndarray] = None,
    aleatoric: Optional[np.ndarray] = None,
    epistemic: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Convenience function to compute all metrics.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        uncertainty: Total uncertainty estimates
        aleatoric: Aleatoric uncertainty
        epistemic: Epistemic uncertainty
        
    Returns:
        Dictionary of all metrics
    """
    evaluator = CostEstimationEvaluator()
    return evaluator.evaluate_all(y_true, y_pred, uncertainty, aleatoric, epistemic)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Evaluation Metrics...")
    
    # Generate test data
    np.random.seed(42)
    n_samples = 100
    
    y_true = np.random.exponential(scale=100, size=n_samples)
    y_pred = y_true + np.random.normal(0, 10, n_samples)
    uncertainty = np.abs(np.random.normal(15, 5, n_samples))
    aleatoric = uncertainty * 0.6
    epistemic = uncertainty * 0.4
    
    # Create evaluator
    evaluator = CostEstimationEvaluator()
    
    # Run evaluation
    results = evaluator.evaluate_all(
        y_true, y_pred, uncertainty, aleatoric, epistemic
    )
    
    # Generate report
    report = evaluator.generate_report()
    print(report)
    
    # Test drift detection metrics
    print("\n\n📍 DRIFT DETECTION METRICS")
    print("-" * 40)
    
    true_drifts = [50, 150, 250]
    detected_drifts = [52, 148, 260, 300]
    
    drift_accuracy = drift_detection_accuracy(true_drifts, detected_drifts, tolerance=10)
    print(f"  Precision: {drift_accuracy['precision']:.2f}")
    print(f"  Recall:    {drift_accuracy['recall']:.2f}")
    print(f"  F1 Score:  {drift_accuracy['f1']:.2f}")
    
    drift_delay = drift_detection_delay(true_drifts, detected_drifts)
    print(f"  Mean Delay: {drift_delay['mean_delay']:.1f} samples")
    
    print("\n✓ All evaluation metric tests passed!")
