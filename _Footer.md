CONCEPT CODED AS MINI -PROJECT LEVEL ALONG WITH HANDWRITTEN DERIVATION OF MATHS 
CODE UNDER DAY 6 IN 
GIT-HUB REPOSITORY ---> [https://github.com/yug-4444/DA____AI___ML]

********1********
# Linear Regression From Scratch
# ----------------------------------------------------------------------------
# Features Implemented:
#
# 1. Ordinary Least Squares (OLS)
#    - Closed Form Solution (Normal Equation using Moore-Penrose Pseudoinverse)
#    - Batch Gradient Descent (BGD)
#    - Stochastic Gradient Descent (SGD)
#    - Mini-Batch Gradient Descent
#    - Newton-Raphson Optimization
#
# 2. Regularization Support
#    - No Regularization
#    - Ridge Regression (L2)
#         * Closed Form Solution
#         * BGD / SGD / Mini-BGD / Newton
#    - Lasso Regression (L1)
#         * Subgradient Descent Based Optimization
#         * Orthogonal Design Closed-Form Soft Thresholding Case
#
# 3. Optimization Enhancements
#    - Feature Standardization (Zero Mean, Unit Variance)
#    - Intercept Excluded from Regularization
#    - Exact Line Search:
#         alpha = (g^T g) / (g^T H g)
#    - Spectral Learning Rate Initialization
#         alpha ≈ 2/(λ_min + λ_max)  [BGD]
#         alpha ≈ 1/λ_max            [Mini-BGD]
#         alpha ≈ 0.5/λ_max          [SGD]
#    - Early Stopping via Gradient Norm Monitoring
#    - Random Data Shuffling for SGD / Mini-BGD
#
# 4. Numerical Stability Features
#    - Moore-Penrose Pseudoinverse for Singular Systems
#    - Protection Against Zero Feature Variance
#    - Safe Eigenvalue-Based Step Size Selection
#
# 5. Utility Functions
#    - Prediction API
#    - Automatic Data Preparation
#    - Automatic Feature Normalization
#    - Gradient and Hessian Abstractions
#    - Comparison Against sklearn Implementations
#================================================================================================


********2********
#================================================================================================
# Locally Weighted Linear Regression (LWLR)
#------------------------------------------------------------------------------------------------
# Lazy learning algorithm:
# For every query point x_c, a new linear regression model
# is fitted using weights determined by the distance from x_c.
#
# Nearby points:
#       large weights
#
# Distant points:
#       small weights
#
# Gaussian Kernel:
#
# w_i = exp(||x_i - x_c||²/-2σ²)
#       
# Weighted Normal Equation:
#
# β = (XᵀWX)^+ XᵀWy
#
# Prediction:
#
# ŷ_c = x_c β
#
# σ controls locality:
#
# Small σ  -> highly local fit (high variance)
# Large σ  -> smoother/global fit
# σ → ∞    -> Ordinary Least Squares
#
# Complexity:
# A new β is computed for every prediction.
# Training cost is almost zero.
# Prediction is expensive.
#================================================================================================


********3********
#================================================================================================
#Logistic Regression
#
# Implemented Features:
#
# Binary Logistic Regression
#   - Batch Gradient Descent (BGD)
#   - Stochastic Gradient Descent (SGD)
#   - Mini-Batch Gradient Descent
#   - Newton-Raphson / IRLS Optimization
#
# Multiclass Classification
#   - One-vs-Rest (OvR)
#   - Softmax Regression (Multinomial Logistic Regression)
#
# Regularization
#   - Unregularized Logistic Regression
#   - L2 Ridge Regularization
#   - Intercept term excluded from regularization
#
# Optimization Enhancements
#   - Feature mean-centering and normalization
#   - Adaptive Hessian-based step-size estimation
#   - Early stopping using gradient norm convergence
#   - Randomized sample shuffling for SGD/Mini-BGD
#
# Numerical Stability Improvements
#   - Sigmoid input clipping to prevent overflow
#   - Stable softmax using max-subtraction trick
#   - Log clipping for cross-entropy computations
#
# Prediction Utilities
#   - Class prediction
#   - Probability prediction
#   - Accuracy evaluation
#
# Implemented entirely using NumPy without machine learning libraries.
# 
#================================================================================================

********4********
#DISCRIMINATION ANALYSES
#
# Implemented Linear Discriminant Analysis (LDA) and
# Quadratic Discriminant Analysis (QDA) from scratch using NumPy.
#
# Features:
# - Multiclass classification support
# - Class prior probability estimation
# - Class mean (centroid) estimation
# - Shared covariance matrix computation for LDA
# - Class-specific covariance matrix computation for QDA
# - Stable log-determinant computation using slogdet
# - Pseudoinverse-based covariance handling for singular matrices
# - Cached covariance inverses for faster prediction
# - Vectorized prediction for multiple samples
# - Unified fit(), predict(), and accuracy() API
#
# Mathematical Foundation:
# Assumes class-conditional Gaussian distributions:
#       P(X | Y = k) ~ N(mu_k, Sigma_k)
#
# LDA:
#     Sigma_k = Sigma (shared covariance)
#     Produces linear decision boundaries.
#
# QDA:
#     Sigma_k differs across classes.
#     Produces quadratic decision boundaries.
#
# Implemented entirely from mathematical formulations
# without relying on external machine learning libraries.
#=========================================================================