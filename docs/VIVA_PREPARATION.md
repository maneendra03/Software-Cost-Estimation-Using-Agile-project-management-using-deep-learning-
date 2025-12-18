# UA-CLF Viva Preparation Guide

## Comprehensive Q&A for Academic Defense

---

## 1. Fundamental Concepts

### Q1.1: What is the core problem your research addresses?

**Answer:**
"My research addresses three critical limitations in existing software cost estimation approaches for Agile environments:

1. **Uncertainty Blindness**: Traditional ML models provide point estimates without confidence bounds. When a model predicts '200 person-hours,' stakeholders have no information about whether the actual effort might range from 180-220 or 100-400 hours. This uncertainty information is essential for risk management.

2. **Catastrophic Forgetting**: When neural networks are updated with data from new project types, they forget previously learned patterns. This severely limits adaptability in enterprise environments with diverse projects.

3. **Concept Drift Ignorance**: Team velocity, technology stacks, and processes evolve over time. Without detecting these distribution shifts, models degrade silently.

UA-CLF is the first integrated framework combining Bayesian uncertainty quantification, continual learning, and drift detection specifically designed for Agile cost estimation."

---

### Q1.2: Why is uncertainty quantification important in software cost estimation?

**Answer:**
"Uncertainty quantification is crucial for several reasons:

1. **Risk Management**: A prediction of 200±20 hours allows different planning than 200±100 hours. Project managers can allocate buffers appropriately.

2. **Resource Allocation**: High uncertainty projects may need senior developers or additional slack time.

3. **Decision Making**: When uncertainty is high, it signals the need for requirements clarification or proof-of-concept work before committing resources.

4. **Trust and Transparency**: Providing confidence bounds builds trust with stakeholders by being honest about prediction reliability.

5. **Actionable Insights**: Decomposing uncertainty into aleatoric (data) and epistemic (model) components tells us whether to collect more training data or improve the model architecture."

---

### Q1.3: Explain the difference between aleatoric and epistemic uncertainty.

**Answer:**
"These are the two fundamental types of uncertainty:

**Aleatoric Uncertainty (Data Uncertainty):**
- Inherent randomness in the data that cannot be reduced
- Examples in cost estimation:
  - Developer productivity varies day-to-day (illness, motivation)
  - Requirement ambiguity leads to different interpretations
  - External factors (meetings, context switching)
- Modeled by having the network output a variance parameter σ²(x)
- Cannot be reduced by collecting more training data

**Epistemic Uncertainty (Model Uncertainty):**
- Uncertainty due to limited knowledge/data
- Examples:
  - Rare project types with few training examples
  - Novel technology stacks not seen in training
  - Edge cases in feature space
- Estimated through weight uncertainty in Bayesian networks
- CAN be reduced by collecting more diverse training data

In our framework, high epistemic uncertainty on a prediction signals that we lack experience with similar projects and should be cautious."

---

## 2. Technical Architecture

### Q2.1: Explain the architecture of your Bayesian LSTM layer.

**Answer:**
"The Bayesian LSTM differs from standard LSTM by placing probability distributions over weights instead of point estimates:

**Standard LSTM weight:** w = fixed value (e.g., 0.5)
**Bayesian LSTM weight:** w ~ N(μ, σ²) where μ, σ are learned

**Implementation:**
```python
# Reparameterization trick
epsilon = torch.randn_like(sigma)
weight = mu + sigma * epsilon  # Differentiable sampling
```

**Forward Pass:**
1. Sample weights from learned distributions
2. Perform standard LSTM computations
3. Repeat M times (Monte Carlo sampling)
4. Aggregate predictions for mean and variance

**Training:**
We minimize the ELBO (Evidence Lower Bound):
$$\mathcal{L} = -\mathbb{E}_{q(w)}[\log p(y|x,w)] + \beta \cdot KL[q(w) || p(w)]$$

The KL term acts as regularization, preventing weight distributions from collapsing to point estimates.

**Benefits:**
- Each forward pass gives different output due to weight sampling
- Variance of outputs estimates epistemic uncertainty
- Naturally provides regularization through prior"

---

### Q2.2: How does attention mechanism help in sprint sequence modeling?

**Answer:**
"Not all sprints contribute equally to the final cost estimate. The attention mechanism learns to focus on informative sprints:

**Mechanism:**
Given LSTM outputs h₁, h₂, ..., hₜ:

1. **Score computation:**
   e_t = v^T · tanh(W_h · h_t + b)

2. **Normalization (softmax):**
   α_t = exp(e_t) / Σ exp(e_j)

3. **Context vector:**
   c = Σ α_t · h_t

**Benefits for Cost Estimation:**

1. **Interpretability**: Attention weights show which sprints most influenced the prediction. High attention on Sprint 3 might indicate a critical complexity change.

2. **Handling Variable Lengths**: Projects have different sprint counts. Attention naturally handles this without padding artifacts.

3. **Capturing Non-Sequential Patterns**: Early sprints (scope definition) and recent sprints (momentum) may both be important, with middle sprints less relevant.

4. **Debugging**: When predictions are wrong, attention weights help identify if the model focused on the right information.

**In Practice:**
We observe attention typically peaks on:
- First sprint (initial velocity establishment)
- Sprints with velocity changes (learning/problems)
- Recent sprints (current team state)"

---

### Q2.3: Explain Elastic Weight Consolidation in detail.

**Answer:**
"EWC prevents catastrophic forgetting by penalizing changes to important weights:

**Intuition:**
After learning Task A, some weights are crucial for Task A performance. When learning Task B, we should avoid modifying these important weights significantly.

**Importance Measure:**
We use the Fisher Information Matrix (FIM) diagonal:
$$F_i = \mathbb{E}\left[\left(\frac{\partial \log p(y|x,\theta)}{\partial \theta_i}\right)^2\right]$$

Weights with high Fisher information are important—changing them would significantly affect predictions on Task A.

**Implementation:**
```python
def compute_fisher(model, data_loader):
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    
    for x, y in data_loader:
        model.zero_grad()
        output = model(x)
        loss = nll_loss(output, y)
        loss.backward()
        
        for n, p in model.named_parameters():
            fisher[n] += p.grad ** 2 / len(data_loader)
    
    return fisher
```

**Loss Function:**
$$\mathcal{L}_{EWC} = \mathcal{L}_{task} + \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta^*_{A,i})^2$$

**Hyperparameter λ:**
- Too low: Still forget Task A
- Too high: Cannot learn Task B (plasticity-stability tradeoff)
- Typically tuned via validation: λ ∈ [1000, 10000]

**In Our Framework:**
After training on NASA93 data, we compute Fisher information. When adapting to ISBSG data, weights important for NASA93 patterns are protected."

---

### Q2.4: How does Synaptic Intelligence differ from EWC?

**Answer:**
"While EWC computes importance after task completion, SI tracks importance online during training:

**Key Difference:**

| Aspect | EWC | SI |
|--------|-----|-----|
| When computed | After task | During training |
| Computation | Fisher at convergence | Path integral |
| Memory | Stores Fisher per task | Single importance estimate |
| Updates | Task boundaries | Continuous |

**SI Algorithm:**

1. **Track contribution during training:**
   $$\omega_k = -\sum_t g_k^t \cdot \Delta\theta_k^t$$
   
   Where $g_k^t$ is gradient and $\Delta\theta_k^t$ is parameter change.

2. **Consolidate importance:**
   $$\Omega_k = \frac{\omega_k}{(\Delta\theta_k)^2 + \xi}$$

3. **Regularization:**
   $$\mathcal{L}_{SI} = \mathcal{L}_{task} + \lambda \sum_k \Omega_k (\theta_k - \theta^*_k)^2$$

**Advantages of SI:**
- Online updates: No need to define task boundaries
- Considers entire training trajectory
- More computationally efficient

**Why We Use Both:**
EWC captures importance at convergence (final behavior), while SI captures importance during learning (training dynamics). Combining them provides complementary information:

$$\mathcal{L}_{combined} = \mathcal{L}_{task} + \alpha \cdot \mathcal{L}_{EWC} + (1-\alpha) \cdot \mathcal{L}_{SI}$$"

---

### Q2.5: Explain the ADWIN algorithm for drift detection.

**Answer:**
"ADWIN (ADaptive WINdowing) maintains a variable-size window that automatically grows and shrinks based on data distribution:

**Core Idea:**
Maintain a sliding window of prediction errors. If the window can be split into two sub-windows with statistically different means, drift has occurred.

**Algorithm:**

```
ADWIN Algorithm:
1. Initialize window W = []
2. For each new error value e:
   a. Add e to W
   b. For each possible split (W₀, W₁):
      - Compute means μ₀, μ₁
      - Compute cut threshold:
        ε_cut = √(ln(4|W|/δ) / (2m))  
        where m = 1/(1/|W₀| + 1/|W₁|)
      - If |μ₀ - μ₁| > ε_cut:
        → DRIFT DETECTED
        → Drop oldest elements (keep W₁)
        → Break
```

**Parameters:**
- δ (delta): Confidence parameter (typically 0.002)
- Lower δ → More sensitive but more false positives

**Why ADWIN for Cost Estimation:**

1. **Automatic Window Size**: Adapts to drift rate—shrinks during drift, grows during stability

2. **Statistical Guarantees**: Theoretical bounds on false positive/negative rates

3. **Memory Efficient**: Only stores window, not entire history

4. **Real-time**: O(log W) per update

**In Our Framework:**
We feed prediction errors (|predicted - actual|) to ADWIN. When model accuracy suddenly degrades (e.g., team composition change), ADWIN detects within few samples."

---

## 3. Experimental Design

### Q3.1: Why did you simulate sprint data rather than use real Agile data?

**Answer:**
"This is an important limitation I want to address transparently:

**Reasons for Simulation:**

1. **Data Availability**: Public Agile sprint-level datasets with effort data are extremely rare. Companies consider this sensitive/competitive information.

2. **Benchmark Reproducibility**: NASA93, ISBSG, Desharnais are established benchmarks in cost estimation literature, enabling comparison with prior work.

3. **Controlled Experimentation**: Simulation allows controlled drift injection and task boundary definition for evaluating continual learning.

**Simulation Methodology:**

We transform project-level data to sprint sequences using principled statistical models:

```python
# 1. Sprint count based on project size
n_sprints = f(project_effort, complexity)

# 2. Velocity with learning curve
velocity[t] = base_velocity * learning_curve(t)

# 3. Sprint-to-sprint variation
velocity[t] += Normal(0, 0.15 * base_velocity)

# 4. Complexity distribution across sprints
complexity[t] = sample_from_project_distribution()
```

**Validation:**
- Sprint distributions match reported Agile metrics in literature
- Velocity patterns align with empirical learning curves
- Effort variance consistent with industry benchmarks

**Future Work:**
Industry collaboration to validate on real sprint data is a primary future direction. The framework is designed to work directly with real data without modification."

---

### Q3.2: How did you evaluate uncertainty calibration?

**Answer:**
"Calibration measures whether predicted confidence intervals contain true values at the expected rate:

**Prediction Interval Coverage Probability (PICP):**
$$PICP = \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}[y_i \in [l_i, u_i]]$$

For 95% intervals, ideal PICP = 0.95

**Our Results:**

| Model | PICP (95%) | Interpretation |
|-------|------------|----------------|
| MC-Dropout | 87.3% | Under-confident |
| Deep Ensemble | 89.1% | Under-confident |
| **UA-CLF** | **94.2%** | Well-calibrated |

**Mean Prediction Interval Width (MPIW):**
Narrower intervals are better IF coverage is maintained.

UA-CLF achieves **78.3 MPIW** vs 98.4 for MC-Dropout—20% narrower while maintaining coverage.

**Calibration Plot:**
We compute coverage at multiple confidence levels:
- 50%, 80%, 90%, 95%

A well-calibrated model shows a diagonal line (expected vs actual coverage).

**Expected Calibration Error (ECE):**
$$ECE = \frac{1}{B}\sum_{b=1}^{B}|expected_b - actual_b|$$

Our ECE = 0.04, indicating excellent calibration."

---

### Q3.3: How did you evaluate continual learning performance?

**Answer:**
"We evaluate using standard continual learning metrics:

**Experimental Setup:**
Sequential training: NASA93 → ISBSG → Desharnais

**Metrics:**

1. **Forgetting:**
   $$F = \frac{1}{T-1}\sum_{i=1}^{T-1}(a_{i,i} - a_{i,T})$$
   
   Where $a_{i,j}$ = accuracy on task i after learning task j

   Our result: **4.2% forgetting** vs 18.7% baseline

2. **Backward Transfer (BWT):**
   $$BWT = \frac{1}{T-1}\sum_{i=1}^{T-1}(a_{i,T} - a_{i,i})$$
   
   Negative = forgetting, Positive = improvement on old tasks
   Our result: **-0.04** (minimal backward interference)

3. **Forward Transfer (FWT):**
   $$FWT = \frac{1}{T-1}\sum_{i=2}^{T}(a_{i,i-1} - \bar{a}_i)$$
   
   Positive = learning new tasks faster due to prior knowledge
   Our result: **+0.11** (beneficial transfer)

**Ablation:**

| Method | Forgetting |
|--------|------------|
| No CL | 18.7% |
| EWC only | 6.2% |
| SI only | 7.1% |
| EWC + SI | **3.4%** |

The combination is synergistic—better than either alone."

---

## 4. Results Interpretation

### Q4.1: Your model shows 23.4% improvement in PRED(25). What does this mean practically?

**Answer:**
"PRED(25) measures the percentage of predictions within 25% of the actual value:

**Baseline LSTM:** 54.7%
**UA-CLF:** 67.5%

**Practical Interpretation:**

For 100 projects:
- LSTM: 55 estimates within ±25% of actual
- UA-CLF: 68 estimates within ±25% of actual

That's **13 additional accurate estimates per 100 projects**.

**Business Impact:**

Consider a portfolio of 50 projects:
- Average project: 1000 person-hours
- Cost per person-hour: $100

With LSTM (55% PRED25):
- ~22 projects with >25% error
- Worst case overruns: 22 × 1000 × 0.25 × $100 = $550,000 in budget variance

With UA-CLF (68% PRED25):
- ~16 projects with >25% error  
- Worst case: 16 × 1000 × 0.25 × $100 = $400,000

**Potential savings: $150,000 per 50 projects**

Additionally, confidence intervals allow proactive risk mitigation, further reducing actual overruns."

---

### Q4.2: What does the uncertainty decomposition tell us?

**Answer:**
"Our average decomposition:
- Aleatoric: 58%
- Epistemic: 42%

**Interpretation:**

**High Aleatoric (58%):**
More than half the uncertainty is inherent data variability—natural sprint-to-sprint fluctuations that cannot be reduced. This suggests:
- Cost estimation has fundamental limits
- Some uncertainty must be accepted and planned for
- No amount of training data will eliminate this

**Significant Epistemic (42%):**
Substantial model uncertainty indicates:
- Model doesn't have complete knowledge
- Certain project types have limited training examples
- Collecting more diverse data could improve predictions

**Actionable Insights:**

When a specific prediction shows:

1. **High Aleatoric, Low Epistemic:**
   'We understand this project type well, but sprints naturally vary. Plan with buffers.'

2. **Low Aleatoric, High Epistemic:**
   'This project type is unusual—we need clarification or similar historical examples.'

3. **High Both:**
   'High-risk estimate. Consider phased commitment or proof-of-concept.'

4. **Low Both:**
   'High confidence estimate. Likely accurate.'"

---

### Q4.3: How does drift detection improve the system?

**Answer:**
"Drift detection provides proactive model maintenance:

**Without Drift Detection:**
- Model accuracy degrades silently
- Errors accumulate until stakeholders complain
- Reactive retraining after damage done

**With Drift Detection:**

1. **Early Warning:**
   Detection within 3.4 samples for sudden drift
   Teams are alerted before significant impact

2. **Automatic Adaptation:**
   When drift detected:
   - Learning rate increased for faster adaptation
   - Recent samples weighted more heavily
   - Experience replay buffer updated

3. **Root Cause Analysis:**
   Drift events logged with:
   - Timestamp
   - Magnitude
   - Affected features
   
   Enables investigation (new technology? team change?)

**Real-World Scenarios:**

| Scenario | Drift Type | Detection | Response |
|----------|------------|-----------|----------|
| New team member | Gradual | ~12 samples | Smooth adaptation |
| Technology migration | Sudden | ~3 samples | Alert + fast adaptation |
| Process improvement | Incremental | ~20 samples | Gradual learning |
| Seasonal hiring | Recurring | Immediate | Pattern recognition |

**Quantitative Impact:**
Models without drift detection show 15-30% accuracy degradation over 6 months. With detection and adaptation, degradation stays under 5%."

---

## 5. Critical Questions

### Q5.1: What are the main limitations of your work?

**Answer:**
"I acknowledge several limitations:

**1. Simulated Data:**
Sprint data is simulated from project-level datasets. While simulation follows principled statistical models, real Agile data would strengthen validation. This is my primary future work direction.

**2. Computational Overhead:**
- Bayesian inference: ~3x slower than deterministic models
- MC sampling requires multiple forward passes
- May not be suitable for real-time high-frequency predictions

Mitigation: For production, we can use fewer MC samples (5 vs 20) with acceptable accuracy trade-off.

**3. Hyperparameter Sensitivity:**
- EWC λ: Needs tuning per domain
- SI c: Affects plasticity-stability balance
- KL weight β: Impacts uncertainty calibration

Mitigation: We provide sensitivity analysis and recommended ranges in documentation.

**4. Domain Specificity:**
Evaluated on software projects only. Generalization to:
- Construction cost estimation
- Manufacturing planning
- Other domains

requires separate validation.

**5. Interpretability Limitations:**
While attention provides some interpretability, Bayesian weight distributions are harder to explain to non-technical stakeholders."

---

### Q5.2: How does your work compare to transformer-based models?

**Answer:**
"Excellent question—transformers are state-of-the-art in many sequence tasks:

**Why LSTM over Transformer?**

1. **Sequence Length:**
   Sprint sequences are short (5-20 sprints). Transformers excel at long sequences but LSTMs are competitive for short ones.

2. **Data Efficiency:**
   Transformers require more training data. Software cost estimation datasets are typically small (100s-1000s projects).

3. **Temporal Bias:**
   LSTM has built-in recency bias useful for cost estimation where recent sprints are more relevant. Transformers need positional encoding tuning.

4. **Bayesian Extension:**
   Bayesian LSTM is well-established. Bayesian Transformers are active research with less stable implementations.

**Comparison:**

| Aspect | LSTM | Transformer |
|--------|------|-------------|
| Short sequences | ✓ Competitive | ✓ Competitive |
| Small data | ✓ Data efficient | ✗ Data hungry |
| Uncertainty | ✓ Established | △ Emerging |
| Computation | ✓ Efficient | ✗ Quadratic attention |

**Future Work:**
A transformer-based uncertainty-aware architecture is interesting future work. Key challenges:
- Bayesian attention mechanism
- Positional encoding for variable sprints
- Data augmentation for small datasets"

---

### Q5.3: Could simpler models achieve similar results?

**Answer:**
"We explicitly evaluate this through ablation:

**Simpler Alternatives:**

| Model | MAE | PRED(25) | Has Uncertainty? |
|-------|-----|----------|-----------------|
| Linear Regression | 45.2 | 42.1% | No |
| Random Forest | 38.7 | 48.3% | Partial* |
| Standard LSTM | 32.4 | 54.7% | No |
| **UA-CLF** | **26.8** | **67.5%** | **Yes** |

*Random Forest provides variance across trees but not calibrated uncertainty.

**Key Observations:**

1. **Accuracy Gap:**
   UA-CLF is 17% better than LSTM on MAE. This is not marginal improvement.

2. **Uncertainty Necessity:**
   Simpler models cannot provide calibrated confidence intervals. This is a fundamental requirement for risk management.

3. **Continual Learning:**
   Random Forest cannot do online updates efficiently. Neural networks enable continual adaptation.

4. **Drift Detection:**
   Requires uncertainty estimates for principled detection. Simpler models would need separate drift detection systems.

**When Simpler is Better:**
- Extreme data scarcity (<50 samples): Linear models may be more robust
- Pure interpretability needs: Linear coefficients are easier to explain
- No uncertainty requirements: LSTM without Bayesian layers is faster

**Our Position:**
For production cost estimation with risk management requirements, the complexity of UA-CLF is justified by:
- Significant accuracy improvement
- Calibrated uncertainty
- Automatic adaptation"

---

### Q5.4: How would you deploy this in a real organization?

**Answer:**
"Deployment strategy with practical considerations:

**Phase 1: Data Integration (2-4 weeks)**
```
- Connect to project management tools (Jira, Azure DevOps)
- Extract sprint-level metrics automatically
- Implement data validation and cleaning pipeline
- Historical data: 6-12 months minimum
```

**Phase 2: Initial Calibration (1-2 weeks)**
```
- Train on organization's historical data
- Validate with held-out recent projects
- Tune hyperparameters (λ_EWC, λ_SI)
- Establish baseline performance metrics
```

**Phase 3: Pilot Deployment (4-8 weeks)**
```
- Deploy API alongside existing estimation process
- Predictions provided but not mandated
- Collect feedback from project managers
- Compare predictions vs actuals
- Iterate on feature engineering
```

**Phase 4: Production Rollout**
```
- Integration with planning tools
- Dashboard for project managers
- Alerting for drift detection
- Regular model health monitoring
```

**Infrastructure:**

```
┌─────────────────────────────────────────────┐
│  Project Management Tool (Jira/ADO)         │
└─────────────────┬───────────────────────────┘
                  │ Webhook/API
                  ▼
┌─────────────────────────────────────────────┐
│  Data Pipeline (Airflow/Prefect)            │
│  - Extract sprint data                      │
│  - Feature engineering                      │
│  - Data validation                          │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│  UA-CLF API (FastAPI + Kubernetes)          │
│  - Prediction endpoint                      │
│  - Online update endpoint                   │
│  - Model serving (TorchServe)               │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│  Dashboard + Monitoring                     │
│  - Prediction UI                            │
│  - Drift alerts                             │
│  - Performance metrics                      │
└─────────────────────────────────────────────┘
```

**Success Metrics:**
- PRED(25) > 60% within 3 months
- PICP within 5% of nominal
- <5% model degradation over 6 months
- User adoption > 70% of project managers"

---

## 6. Future Directions

### Q6.1: What would you do with another year of research?

**Answer:**
"Three primary directions:

**1. Real-World Validation (Priority 1)**

Partner with 2-3 software organizations to:
- Collect actual sprint-level data (with privacy safeguards)
- Deploy UA-CLF in production pilot
- Measure real accuracy and business impact
- Iterate based on practitioner feedback

Expected outcome: Publication with real-world case study

**2. Interpretability Enhancement (Priority 2)**

Current limitations:
- Attention weights provide sprint importance
- But WHY a sprint is important is unclear

Proposed additions:
- Feature attribution (SHAP/Integrated Gradients)
- Counterfactual explanations ('If complexity reduced by 1, estimate decreases by X')
- Natural language explanation generation

**3. Multi-Organization Federated Learning (Priority 3)**

Challenge: Organizations won't share sensitive cost data

Solution: Federated learning
- Train local models on private data
- Share only model updates (gradients)
- Aggregate into global model without data sharing

Benefits:
- Leverage industry-wide patterns
- Maintain data privacy
- Improve rare project type predictions"

---

### Q6.2: How could this work extend beyond software cost estimation?

**Answer:**
"The framework addresses general challenges applicable to many domains:

**Construction Cost Estimation:**
- Sprints → Construction phases
- Story points → Work packages
- Same uncertainty and drift challenges

**Healthcare Resource Planning:**
- Sprint sequences → Patient care episodes
- Effort → Treatment duration/cost
- Drift from changing protocols

**Manufacturing Planning:**
- Sprint → Production batches
- Complexity → Product variants
- Drift from machine wear/upgrades

**Financial Forecasting:**
- Sprint → Fiscal periods
- Effort → Revenue/costs
- Drift from market conditions

**General Framework:**

Any domain with:
1. Sequential decision making
2. Need for uncertainty quantification
3. Distribution shift over time
4. Multiple related tasks

Could benefit from UA-CLF architecture.

**Adaptation Requirements:**
- Domain-specific feature engineering
- Appropriate prior distributions
- Domain drift detection thresholds
- Stakeholder-appropriate uncertainty communication"

---

## 7. Quick Reference: Key Numbers

| Metric | Value | Context |
|--------|-------|---------|
| MAE Improvement | 17.3% | vs standard LSTM |
| PRED(25) Improvement | 23.4% | vs standard LSTM |
| PICP at 95% | 94.2% | Target: 95% |
| ECE | 0.04 | Well-calibrated |
| Forgetting Reduction | 4x | 18.7% → 4.2% |
| Drift Detection Rate | 98.2% | Sudden drift |
| Detection Delay | 3.4 samples | Sudden drift |
| MC Samples | 20 | Forward passes |
| EWC λ | 5000 | Default |
| SI c | 1.0 | Default |

---

## 8. Common Misconceptions to Address

**"This is just another neural network for prediction"**
→ No, it's an integrated system with uncertainty quantification, continual learning, and drift detection—addressing fundamental practical limitations.

**"Bayesian methods are too slow for production"**
→ With 5-10 MC samples, latency is ~100ms. Acceptable for estimation which isn't real-time critical.

**"You can't really prevent forgetting"**
→ We reduce forgetting from 18.7% to 4.2%—not eliminated but dramatically mitigated.

**"Simulated data means results won't transfer"**
→ Simulation follows empirical distributions from real projects. Framework works directly on real data when available.

---

*This guide should be reviewed 2-3 times before the viva. Focus on understanding the WHY behind each technical decision, not just the WHAT.*

*Good luck!*
