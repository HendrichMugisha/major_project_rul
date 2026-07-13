PROJECT REPORT: ZEROTH REVIEW (SYNOPSIS)

1. Title

Predicting Remaining Useful Life (RUL) Prediction of Turbofan Engines Using Machine Learning

2. Aim & Objectives

Aim:
To design, develop, and evaluate a robust, highly accurate, and computationally efficient Predictive Maintenance (PdM) framework capable of estimating the Remaining Useful Life (RUL) of commercial aircraft turbofan engines using multivariate thermodynamic time-series data.

Specific Objectives:

Data Preprocessing & Normalization: To systematically process the NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) run-to-failure dataset. This includes filtering redundant sensors with zero variance, applying Min-Max scaling to standardize disparate continuous thermodynamic variables (e.g., temperatures, pressures, and bypass ratios), and defining a mathematically rigorous Piecewise Linear RUL target function to accurately represent the engine's initial steady-state health.

Advanced Temporal Feature Engineering: To capture and mathematically represent the temporal degradation signatures of the turbofan engine. This will be achieved by extracting multi-scale patterns from the operational history utilizing techniques such as rolling-window statistics (moving averages, moving standard deviations), exponential smoothing, and local gradient (slope) calculations.

Model Selection, Benchmarking, & Optimization: To train, evaluate, and benchmark a diverse array of Machine Learning algorithms (e.g., Random Forest, XGBoost, Support Vector Regressors) against deep learning baselines (e.g., LSTMs, 1D-CNNs). Rigorous hyperparameter tuning via Grid Search or Bayesian Optimization will be conducted to identify the optimal architecture balancing predictive accuracy and computational efficiency.

Integration of Explainable AI (XAI): To implement post-hoc Explainability frameworks such as SHAP (SHapley Additive exPlanations) or LIME (Local Interpretable Model-agnostic Explanations). This objective transitions the prognostic model from an opaque "black-box" estimator to a transparent diagnostic tool capable of highlighting the specific component anomalies driving the RUL prediction.

Aviation-Specific Safety Evaluation: To evaluate the prognostic model's viability using standard statistical metrics (e.g., Root Mean Square Error - RMSE, Mean Absolute Error - MAE) alongside domain-specific scoring functions. Specifically, the model will be evaluated against the NASA Asymmetric Scoring Function, which applies heavy exponential penalties to late predictions (overestimating RUL, risking mid-flight failure) while applying lighter penalties to early predictions (underestimating RUL, risking early maintenance).

3. Introduction

The commercial aviation industry operates under the strictest safety, regulatory, and economic margins of any global transportation sector. At the heart of this industry lies the turbofan engine—a highly complex, capital-intensive asset subjected to extreme thermal stresses, mechanical friction, and aerodynamic loads. Historically, aircraft engine maintenance has been governed by two primary paradigms: fixed-schedule preventative maintenance (performing overhauls at strict flight-hour intervals regardless of actual engine health) and reactive corrective maintenance (repairing components only after a failure occurs). Both strategies are highly inefficient. Preventative maintenance leads to the premature disposal of components with remaining operational life, while reactive maintenance invites the unacceptable risk of unplanned, catastrophic groundings or mid-flight engine shutdowns.

Predictive Maintenance (PdM) represents a paradigm shift, leveraging the proliferation of the Internet of Things (IoT) and Artificial Intelligence (AI) to monitor asset health continuously. By analyzing high-frequency multivariate telemetry data, PdM systems forecast the exact Remaining Useful Life (RUL) of an engine—defined as the number of flight cycles remaining before the engine's performance degrades beyond safe operational thresholds.

While advanced deep learning models have achieved remarkable accuracy in tracking thermodynamic degradation, they often introduce severe operational bottlenecks. Complex sequential networks demand high computational resources and operate as opaque "black boxes." In aerospace engineering, mechanics, dispatchers, and regulatory bodies require explicit, mathematically verifiable diagnostic justification before approving the removal of a multi-million-dollar engine from service.

This project addresses this critical industry challenge by developing an end-to-end machine learning pipeline that accurately predicts engine RUL while prioritizing computational efficiency and diagnostic transparency. By heavily investing in advanced temporal feature engineering, the project aims to empower lighter, classical machine learning ensembles to achieve state-of-the-art accuracy, ultimately delivering a prognostic tool that is both highly accurate and readily interpretable by human operators.

4. Literature Survey

A comprehensive review of existing literature reveals a dynamic evolution in turbofan engine RUL prediction methodologies. The academic landscape has shifted from basic degradation modeling to highly complex deep neural networks, and is currently experiencing a pivot toward hybrid architectures and Explainable AI (XAI).

4.1. Deep Learning & Sequential Modeling
The foundational application of deep learning to the NASA C-MAPSS dataset demonstrated the unprecedented power of neural networks in handling raw, sequential telemetry without manual feature engineering. Sateesh Babu et al. (2016) introduced Deep Convolutional Neural Networks (CNNs) to successfully capture spatial sensor correlations. Subsequently, Zheng et al. (2017) and Sherifi (2024) proved that Long Short-Term Memory (LSTM) networks excel at mapping long-term temporal dependencies in degradation trajectories. More recently, Mo et al. (2021) demonstrated that Transformer encoders with self-attention mechanisms can effectively weigh historical sensor readings to improve RUL accuracy. While these models yield low RMSE scores, Vollert & Theissler (2021) caution that their high computational demands and lack of interpretability hinder their deployment in legacy aviation systems.

4.2. Classical Machine Learning & Feature Engineering
Conversely, a growing body of research highlights that classical algorithms can remain highly competitive—and often superior in deployability—if paired with rigorous data engineering. Studies (e.g., Anonymous Authors, 2026; Rastogi et al., 2024) demonstrate that mathematically flattening the temporal history of the engine using rolling statistics (mean, variance, skewness) allows tree-based ensembles like Random Forest, XGBoost, and LightGBM (Krok et al., 2025) to achieve state-of-the-art accuracy. These models benefit from significantly reduced training times and native feature importance metrics.

4.3. Target Variable Definition (Piecewise RUL)
Early prognostic research modeled engine degradation as a linear countdown from cycle zero. However, mechanical wear does not behave linearly; an engine experiences a prolonged healthy steady-state before rapid deterioration initiates. Peters (2020) and subsequent researchers standardized the "Piecewise Linear RUL" approach, mathematically capping the maximum RUL (typically around 125 to 130 cycles). This methodology effectively prevents machine learning algorithms from over-fitting to early-stage healthy operational noise, drastically reducing early-prediction error variance.

4.4. Hybrid Architectures and Physics-Informed Neural Networks (PINNs)
To bridge the gap between pure data-driven models and physical reality, researchers have explored hybrid approaches. Arias Chao et al. (2021) and Huang et al. (2021) proposed fusing physics-based degradation models with deep learning architectures. Similarly, Li et al. (2019) utilized directed acyclic graph networks combining CNNs and LSTMs to capture both spatial sensor fusion and temporal degradation concurrently, establishing new benchmarks for RMSE on complex sub-datasets.

4.5. Explainable AI (XAI) in Prognostics
The most critical frontier in modern aviation PdM is model transparency. Protopapadakis et al. (2022) explored LIME for deep neural networks on aeroengines. Furthermore, Ficarella & Chiodo (2024) and Zhao et al. (2022) emphasize the absolute necessity of frameworks like SHAP to isolate specific mechanical failures. These frameworks ensure that RUL predictions are backed by traceable thermodynamic anomalies, transitioning the AI from an abstract calculator to a digital diagnostic assistant.

5. Research Gap

Despite the abundance of literature surrounding the NASA C-MAPSS dataset, several critical, operationally focused research gaps remain unresolved:

The Accuracy vs. Interpretability Trade-off: The overwhelming majority of state-of-the-art architectures (such as deep Transformers and Bi-LSTMs) act as "black boxes." While they boast minimal error rates, maintenance crews cannot reverse-engineer why the model predicted an imminent failure, rendering the prediction legally and operationally difficult to act upon.

Architectural Flexibility and Edge Deployment: There is an ongoing debate regarding the necessity of computationally heavy Deep Learning models versus highly optimized, lightweight Machine Learning ensembles. Current literature often ignores the constraints of real-world airline IT infrastructure, where models must ideally run on legacy hardware or edge devices (e.g., FADEC systems) without massive GPU clusters.

Actionable Diagnostics from Feature Engineering: While rolling-window feature engineering has been proven to enhance classical models, a gap exists in effectively translating the resulting complex feature spaces (e.g., "Rolling 30-cycle variance of Sensor 14") into comprehensive, real-time diagnostic indicators that align with practical, human-readable aerospace maintenance procedures.

Handling Non-Stationary Operational Noise: While basic models perform well on steady-state flight profiles (like C-MAPSS FD001), models often suffer severe performance degradation when exposed to multi-condition datasets where altitude and throttle changes mask the underlying thermodynamic wear. Robust feature extraction techniques resilient to operational regime shifts are underexplored in classical ensemble implementations.

6. Proposed Methodology

To systematically bridge these gaps, this project proposes a comprehensive, multi-stage machine learning pipeline focusing heavily on data preparation and temporal flattening:

Step 1: Dataset Acquisition & Exploratory Data Analysis (EDA)

Utilize the publicly available NASA C-MAPSS run-to-failure dataset (specifically utilizing sub-datasets FD001 and potentially expanding to FD003 for complex fault modes).

Sensor Pruning: Conduct variance thresholding to programmatically identify and drop redundant sensors (e.g., fan speed, bypass pressure) that exhibit zero variance over the engine's lifespan.

Normalization: Apply Min-Max scaling to standardize the multi-variate sensor ranges ($[0, 1]$), ensuring that parameters with massive nominal values (like temperatures) do not disproportionately heavily weight the learning algorithm compared to small-scale ratios (like bypass ratios).

Target Definition: Engineer a Piecewise Linear Target Variable, capping the initial RUL at a predefined threshold (e.g., 125 cycles) to accurately represent the engine's early healthy operational state and prevent premature degradation learning.

Step 2: Feature Engineering & Temporal Flattening

To bypass the need for recurrent neural networks, the time-series data will be transformed into a flattened, high-dimensional tabular format.

Rolling Statistics: For a predefined sliding lookback window ($w = 15, 30$ cycles), calculate rolling mathematical summaries for each active sensor, including Moving Averages (MA), Moving Standard Deviations (volatility detection), and Minimum/Maximum thresholds.

Degradation Gradients: Calculate the linear slope of sensor values over the rolling window to quantify the rate of change of thermodynamic deterioration.

Step 3: Model Selection, Training, & Optimization

Establish a robust baseline using interpretable classical algorithms (e.g., Multiple Linear Regression, Support Vector Regression).

Iteratively train and benchmark advanced ensemble architectures (e.g., Random Forest, XGBoost, LightGBM).

Perform rigorous K-Fold Cross-Validation and hyperparameter optimization (GridSearchCV/RandomizedSearchCV) to tune tree depth, learning rates, and estimator counts, strictly preventing overfitting on end-of-life variance.

Step 4: Explainability Integration & Aviation-Specific Evaluation

Integrate XAI frameworks (e.g., SHAP) to extract both global feature importance (identifying the most critical sensors across the fleet) and local feature importance (explaining the prediction for one specific engine on one specific day).

Evaluation Metrics: Evaluate the candidate models using standard statistical metrics (RMSE, MAE). Critically, models will also be evaluated using the NASA Asymmetric Scoring Function ($s = \sum \exp(|d|/a) - 1$), where $a=13$ for late predictions ($d>0$) and $a=10$ for early predictions ($d<0$). This heavily penalizes models that predict an engine will last longer than it actually does.

7. Expected Outcomes / Novelty

Expected Outcomes:

A highly optimized, robust Machine Learning pipeline capable of predicting Turbofan RUL with an RMSE competitive with Deep Learning state-of-the-art, while requiring a fraction of the computational training time.

A comprehensive comparative analysis detailing the explicit trade-offs between predictive performance, training latency, and interpretability across different modeling approaches (Ensembles vs. Neural Networks).

The development of a conceptual or interactive deployment dashboard (e.g., using Streamlit) that visualizes the RUL countdown trajectory alongside dynamic diagnostic indicators driven by SHAP values.

Novelty:
The novelty of this project lies in its holistic, operationally focused framework. Rather than blindly chasing incremental accuracy improvements with increasingly opaque, complex neural networks, this project actively seeks to solve the "black-box" dilemma hindering AI adoption in aviation. By prioritizing advanced feature engineering and Explainable AI alongside predictive power, the framework aims to provide maintenance planners with a tool that delivers both a highly accurate failure timeline and the mathematical, thermodynamic justification required to confidently schedule preventative interventions.

8. References

Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). "Damage propagation modeling for aircraft engine run-to-failure simulation." Prognostics and Health Management (PHM), 2008 International Conference on. IEEE.

Sateesh Babu, G., Zhao, P., & Li, X. (2016). "Deep convolutional neural network based regression approach for estimation of remaining useful life." International Conference on Database Systems for Advanced Applications. Springer.

Zheng, S., Ristovski, K., Farahat, A., & Gupta, C. (2017). "Long short-term memory network for remaining useful life estimation." 2017 IEEE International Conference on Prognostics and Health Management (ICPHM).

Mathew, V., Toby, T., Singh, V., Rao, B. M., & Kumar, M. G. (2017). "Prediction of remaining useful life (RUL) of turbofan engine using machine learning." 2017 IEEE International Conference on Circuits and Systems (ICCS).

Protopapadakis, G., Apostolidis, A., & Kalfas, A. I. (2022). "Explainable and Interpretable AI-Assisted Remaining Useful Life Estimation for Aeroengines." Proceedings of ASME Turbo Expo.

Vollert, S., & Theissler, A. (2021). "Challenges of machine learning-based RUL prognosis: A review on NASA’s C-MAPSS data set." 2021 IEEE 26th International Conference on Emerging Technologies and Factory Automation (ETFA).

Sherifi, A. (2024). "Turbofan Engine Remaining Useful Life (RUL) Prediction Based on Bi-Directional Long Short-Term Memory (BLSTM)." arXiv preprint arXiv:2411.16422.

Ficarella, A., & Chiodo, L. S. (2024). "An explainable approach for prediction of remaining useful life in turbofan condition monitoring." Neural Computing and Applications.

Peters, K. (2020). "Predictive maintenance of turbofan engines: Exploratory data analysis and baseline model." Towards Data Science.

Zhou, Y., et al. (2023). "Remaining Useful Life Prediction of Aircraft Turbofan Engine Based on Random Forest Feature Selection and Multi-Layer Perceptron." MDPI Applied Sciences.

Ahmad, W., et al. (2024). "Boosting Regression Assistive Predictive Maintenance of the Aircraft Engine with Random-Sampling Based Class Balancing." ResearchGate.

Anonymous Authors. (2026). "Remaining Useful Life Estimation for Turbofan Engines: A Comparative Study of Classical, CNN, and LSTM Approaches." arXiv preprint arXiv:2604.27234v1.

Rastogi, H., et al. (2024). "HPC-Aware Feature Engineering for Predictive Maintenance Using NASA C-MAPSS FD001." GitHub Repositories.

Da Costa, et al. (2024). "Advancing aircraft engine RUL predictions: an interpretable integrated approach of feature engineering and aggregated feature importance." PMC / Nature Engineering.

Li, X., et al. (2021). "A Remaining Useful Life Prognosis of Turbofan Engine Using Temporal and Spatial Feature Fusion." PMC / Applied Sciences.

Kim, M., et al. (2020). "Remaining Useful Life Prognosis for Turbofan Engine Using Explainable Deep Neural Networks with Dimensionality Reduction." MDPI Sensors.

Altin, M., et al. (2026). "Predictive maintenance in aircraft engine maintenance using the C-MAPSS dataset: performance comparison and evaluation of machine learning classification algorithms." AI EDAM | Cambridge Core.

Mo, Y., Wu, Q., Li, X., & Huang, B. (2021). "Remaining useful life estimation via transformer encoder with self-attention." IEEE Transactions on Neural Networks and Learning Systems.

Li, J., Li, X., & He, D. (2019). "A directed acyclic graph network combined with CNN and LSTM for remaining useful life prediction." IEEE Access.

Ellefsen, A. L., Bjørlykhaug, E., Æsøy, V., Ushakov, S., & Zhang, H. (2019). "Remaining useful life predictions for turbofan engine degradation using semi-supervised deep architecture." Reliability Engineering & System Safety.

Huang, C., et al. (2021). "A novel hybrid CNN-LSTM model for remaining useful life prediction of aircraft engine." IEEE International Conference on Prognostics and Health Management.

Krok, A., et al. (2025). "Application of LightGBM and feature engineering for predictive maintenance in aerospace." Journal of Aerospace Information Systems.

Arias Chao, M., Kouta, C., Fink, O., & Zio, E. (2021). "Fusing physics-based and deep learning models for prognostics." Reliability Engineering & System Safety.

Hsu, C.-W., & Liu, C.-H. (2023). "A comparative study of time-series forecasting for aircraft engine RUL." Aerospace Science and Technology.

Zhao, Z., et al. (2022). "Interpretable machine learning for aviation safety: A review." IEEE Transactions on Aerospace and Electronic Systems.