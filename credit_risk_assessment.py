"""
================================================================================
PROJECT 2: Credit Risk Assessment System
Industry-Oriented Machine Learning Project
================================================================================

This project builds a machine learning model to assess credit risk and predict
loan default probability for financial institutions.

Author: SUDARSINI
Date: March 2025
Version: 1.0
"""

# ============================================================================
# SECTION 1: IMPORT LIBRARIES
# ============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score, precision_recall_curve
)
from imblearn.over_sampling import SMOTE
import joblib

# Set up directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
VIZ_DIR = os.path.join(BASE_DIR, 'visualizations')

for dir_path in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, VIZ_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

print("="*80)
print("🚀 PROJECT 2: CREDIT RISK ASSESSMENT SYSTEM")
print("="*80)
print(f"📁 Project Directory: {BASE_DIR}")
print(f"📊 Data Directory: {DATA_DIR}")
print(f"💾 Models Directory: {MODELS_DIR}")
print(f"📈 Outputs Directory: {OUTPUTS_DIR}")
print("="*80)

# ============================================================================
# SECTION 2: DATA GENERATION & LOADING
# ============================================================================

def generate_loan_data(n_applicants=10000, save=True):
    """
    Generate synthetic loan application data for credit risk assessment
    """
    print("\n" + "="*80)
    print("📊 STEP 1: GENERATING LOAN APPLICATION DATA")
    print("="*80)
    
    np.random.seed(42)
    
    print(f"🔄 Generating data for {n_applicants} loan applicants...")
    
    # Generate realistic loan applicant data
    data = {
        'applicant_id': range(1, n_applicants + 1),
        
        # Demographics
        'age': np.random.randint(18, 70, n_applicants),
        'gender': np.random.choice(['Male', 'Female'], n_applicants, p=[0.6, 0.4]),
        'education': np.random.choice(
            ['High School', 'Bachelor', 'Master', 'PhD'], 
            n_applicants, 
            p=[0.3, 0.4, 0.2, 0.1]
        ),
        'employment_status': np.random.choice(
            ['Employed', 'Self-Employed', 'Unemployed', 'Retired'], 
            n_applicants, 
            p=[0.65, 0.2, 0.1, 0.05]
        ),
        
        # Financial indicators
        'annual_income': np.random.normal(50000, 30000, n_applicants).clip(10000, 300000),
        'credit_score': np.random.normal(650, 100, n_applicants).clip(300, 850),
        'existing_loans': np.random.randint(0, 5, n_applicants),
        'total_debt': np.random.normal(20000, 15000, n_applicants).clip(0, 150000),
        'debt_to_income_ratio': np.random.uniform(0, 0.6, n_applicants),
        
        # Loan details
        'loan_amount': np.random.normal(25000, 15000, n_applicants).clip(1000, 100000),
        'loan_term': np.random.choice([12, 24, 36, 48, 60], n_applicants, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
        'interest_rate': np.random.uniform(5, 20, n_applicants),
        
        # Payment history
        'late_payments_30d': np.random.poisson(0.5, n_applicants).clip(0, 10),
        'late_payments_60d': np.random.poisson(0.2, n_applicants).clip(0, 5),
        'bankruptcy': np.random.choice([0, 1], n_applicants, p=[0.95, 0.05]),
        
        # Home ownership
        'home_ownership': np.random.choice(
            ['Own', 'Rent', 'Mortgage', 'Other'], 
            n_applicants, 
            p=[0.4, 0.3, 0.25, 0.05]
        )
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable: Default (1 = will default, 0 = will pay)
    # Business logic for default probability
    default_score = (
        (df['credit_score'] < 600) * 0.3 +
        (df['debt_to_income_ratio'] > 0.4) * 0.25 +
        (df['late_payments_30d'] > 2) * 0.2 +
        (df['bankruptcy'] == 1) * 0.15 +
        (df['employment_status'] == 'Unemployed') * 0.1 +
        (df['existing_loans'] > 3) * 0.05 +
        (df['loan_amount'] > df['annual_income'] * 0.5) * 0.1
    )
    
    # Normalize and create default flag
    default_probability = default_score / default_score.max()
    df['default'] = (np.random.random(n_applicants) < default_probability).astype(int)
    
    print(f"✅ Data generated successfully!")
    print(f"   - Total applicants: {len(df)}")
    print(f"   - Default cases: {df['default'].sum()}")
    print(f"   - Default rate: {df['default'].mean()*100:.2f}%")
    print(f"   - Good credit cases: {(df['default']==0).sum()}")
    
    # Calculate additional risk metrics
    df['payment_to_income'] = df['loan_amount'] / df['annual_income']
    df['credit_utilization'] = df['total_debt'] / df['annual_income']
    
    # Save to CSV
    if save:
        csv_path = os.path.join(DATA_DIR, 'loan_data.csv')
        df.to_csv(csv_path, index=False)
        print(f"   - Data saved to: {csv_path}")
    
    return df

# Generate data
df = generate_loan_data(n_applicants=10000)

print("\n📋 Sample Data (First 5 rows):")
print(df.head())

print("\n📊 Data Statistics:")
print(df.describe())

# ============================================================================
# SECTION 3: EXPLORATORY DATA ANALYSIS
# ============================================================================

def perform_eda(df):
    """
    Perform exploratory data analysis and create visualizations
    """
    print("\n" + "="*80)
    print("📈 STEP 2: EXPLORATORY DATA ANALYSIS")
    print("="*80)
    
    # Create EDA plots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. Default Distribution
    default_counts = df['default'].value_counts()
    axes[0, 0].bar(['No Default', 'Default'], default_counts.values, 
                   color=['green', 'red'])
    axes[0, 0].set_title('Loan Default Distribution')
    axes[0, 0].set_ylabel('Number of Applicants')
    for i, v in enumerate(default_counts.values):
        axes[0, 0].text(i, v + 50, str(v), ha='center', fontweight='bold')
    
    # 2. Default by Credit Score
    df['credit_score_bin'] = pd.cut(df['credit_score'], 
                                     bins=[300, 500, 600, 700, 800, 850],
                                     labels=['Poor', 'Fair', 'Good', 'Very Good', 'Excellent'])
    default_by_credit = df.groupby('credit_score_bin')['default'].mean()
    axes[0, 1].bar(range(len(default_by_credit)), default_by_credit.values, color='coral')
    axes[0, 1].set_title('Default Rate by Credit Score')
    axes[0, 1].set_xlabel('Credit Score Category')
    axes[0, 1].set_ylabel('Default Rate')
    axes[0, 1].set_xticklabels(default_by_credit.index, rotation=45)
    
    # 3. Default by Debt-to-Income Ratio
    df['dti_bin'] = pd.cut(df['debt_to_income_ratio'], 
                           bins=[0, 0.2, 0.4, 0.6, 1.0],
                           labels=['Low', 'Medium', 'High', 'Very High'])
    default_by_dti = df.groupby('dti_bin')['default'].mean()
    axes[0, 2].bar(range(len(default_by_dti)), default_by_dti.values, color='orange')
    axes[0, 2].set_title('Default Rate by Debt-to-Income Ratio')
    axes[0, 2].set_xlabel('DTI Category')
    axes[0, 2].set_ylabel('Default Rate')
    
    # 4. Income Distribution by Default
    df[df['default']==0]['annual_income'].hist(alpha=0.5, label='No Default', bins=50, ax=axes[1,0])
    df[df['default']==1]['annual_income'].hist(alpha=0.5, label='Default', bins=50, ax=axes[1,0])
    axes[1,0].set_title('Annual Income Distribution')
    axes[1,0].set_xlabel('Annual Income ($)')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].legend()
    
    # 5. Loan Amount by Default
    df[df['default']==0]['loan_amount'].hist(alpha=0.5, label='No Default', bins=50, ax=axes[1,1])
    df[df['default']==1]['loan_amount'].hist(alpha=0.5, label='Default', bins=50, ax=axes[1,1])
    axes[1,1].set_title('Loan Amount Distribution')
    axes[1,1].set_xlabel('Loan Amount ($)')
    axes[1,1].set_ylabel('Frequency')
    axes[1,1].legend()
    
    # 6. Correlation Heatmap
    numerical_cols = ['age', 'annual_income', 'credit_score', 'debt_to_income_ratio', 
                      'loan_amount', 'interest_rate', 'late_payments_30d', 'default']
    corr_matrix = df[numerical_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1,2])
    axes[1,2].set_title('Feature Correlations')
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(VIZ_DIR, 'eda_analysis.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✅ EDA plots saved to: {plot_path}")
    
    plt.show()
    
    # Print summary statistics
    print("\n📊 Key Statistics:")
    print(f"   Average Credit Score: {df['credit_score'].mean():.0f}")
    print(f"   Average Debt-to-Income: {df['debt_to_income_ratio'].mean():.2f}")
    print(f"   Average Loan Amount: ${df['loan_amount'].mean():,.0f}")
    print(f"   Average Annual Income: ${df['annual_income'].mean():,.0f}")
    print(f"   Bankruptcy Rate: {df['bankruptcy'].mean()*100:.2f}%")
    
    return df

# Perform EDA
df = perform_eda(df)

# ============================================================================
# SECTION 4: DATA PREPROCESSING
# ============================================================================

def preprocess_data(df):
    """
    Preprocess data for machine learning
    """
    print("\n" + "="*80)
    print("🔄 STEP 3: DATA PREPROCESSING")
    print("="*80)
    
    # Separate features and target
    exclude_cols = ['default', 'applicant_id', 'credit_score_bin', 'dti_bin']
    X = df.drop([col for col in exclude_cols if col in df.columns], axis=1)
    y = df['default']
    
    print(f"📊 Initial feature count: {len(X.columns)}")
    
    # Encode categorical variables
    categorical_cols = X.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
        print(f"   Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # Scale numerical features
    scaler = StandardScaler()
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    print(f"\n✅ Preprocessing complete!")
    print(f"   Feature shape: {X.shape}")
    print(f"   Class distribution: {y.value_counts().to_dict()}")
    
    return X, y, label_encoders, scaler

# Preprocess data
X, y, label_encoders, scaler = preprocess_data(df)

# ============================================================================
# SECTION 5: TRAIN-TEST SPLIT WITH STRATIFICATION
# ============================================================================

def split_data(X, y):
    """
    Split data into training and testing sets
    """
    print("\n" + "="*80)
    print("✂️ STEP 4: TRAIN-TEST SPLIT")
    print("="*80)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Training set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"   Test set: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
    print(f"   Training default rate: {y_train.mean()*100:.2f}%")
    print(f"   Test default rate: {y_test.mean()*100:.2f}%")
    
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = split_data(X, y)

# ============================================================================
# SECTION 6: HANDLE CLASS IMBALANCE WITH SMOTE
# ============================================================================

print("\n" + "="*80)
print("⚖️ STEP 5: HANDLING CLASS IMBALANCE")
print("="*80)

print(f"Before SMOTE - Class distribution:")
print(f"   Non-Default: {(y_train==0).sum()} ({(y_train==0).mean()*100:.2f}%)")
print(f"   Default: {(y_train==1).sum()} ({(y_train==1).mean()*100:.2f}%)")

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"\nAfter SMOTE - Class distribution:")
print(f"   Non-Default: {(y_train_balanced==0).sum()} ({(y_train_balanced==0).mean()*100:.2f}%)")
print(f"   Default: {(y_train_balanced==1).sum()} ({(y_train_balanced==1).mean()*100:.2f}%)")

# ============================================================================
# SECTION 7: MODEL TRAINING
# ============================================================================

def train_models(X_train, y_train, X_test, y_test):
    """
    Train multiple models and evaluate performance
    """
    print("\n" + "="*80)
    print("🤖 STEP 6: MODEL TRAINING")
    print("="*80)
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced'),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n📌 Training {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'cv_auc_mean': cv_scores.mean(),
            'cv_auc_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        print(f"   ✅ Accuracy: {accuracy:.4f}")
        print(f"   ✅ Precision: {precision:.4f}")
        print(f"   ✅ Recall: {recall:.4f}")
        print(f"   ✅ F1-Score: {f1:.4f}")
        print(f"   ✅ ROC-AUC: {roc_auc:.4f}")
        print(f"   ✅ CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return results

# Train models with balanced data
model_results = train_models(X_train_balanced, y_train_balanced, X_test, y_test)

# ============================================================================
# SECTION 8: MODEL COMPARISON
# ============================================================================

def compare_models(model_results):
    """
    Compare model performance and select best model
    """
    print("\n" + "="*80)
    print("📊 STEP 7: MODEL COMPARISON")
    print("="*80)
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame({
        name: {
            'Accuracy': results['accuracy'],
            'Precision': results['precision'],
            'Recall': results['recall'],
            'F1-Score': results['f1'],
            'ROC-AUC': results['roc_auc']
        }
        for name, results in model_results.items()
    }).T
    
    print("\n📈 Model Performance Comparison:")
    print(comparison_df.round(4))
    
    # Find best model (by F1-Score for imbalanced data)
    best_model_name = max(model_results, key=lambda x: model_results[x]['f1'])
    best_model = model_results[best_model_name]['model']
    best_results = model_results[best_model_name]
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   F1-Score: {best_results['f1']:.4f}")
    print(f"   ROC-AUC: {best_results['roc_auc']:.4f}")
    
    # Create comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot comparison
    comparison_df.plot(kind='bar', ax=axes[0])
    axes[0].set_title('Model Performance Comparison')
    axes[0].set_xlabel('Models')
    axes[0].set_ylabel('Score')
    axes[0].legend(loc='lower right')
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45)
    
    # ROC Curves
    for name, results in model_results.items():
        fpr, tpr, _ = roc_curve(y_test, results['y_pred_proba'])
        roc_auc = results['roc_auc']
        axes[1].plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')
    
    axes[1].plot([0, 1], [0, 1], 'k--', label='Random')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(OUTPUTS_DIR, 'model_comparison.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Model comparison plot saved to: {plot_path}")
    
    plt.show()
    
    return best_model, best_model_name, best_results

# Compare models
best_model, best_model_name, best_results = compare_models(model_results)

# ============================================================================
# SECTION 9: HYPERPARAMETER TUNING
# ============================================================================

def tune_model(best_model_name, X_train, y_train):
    """
    Perform hyperparameter tuning for the best model
    """
    print("\n" + "="*80)
    print("🎯 STEP 8: HYPERPARAMETER TUNING")
    print("="*80)
    
    if best_model_name == 'Random Forest':
        print("🔍 Tuning Random Forest hyperparameters...")
        
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'class_weight': ['balanced']
        }
        
        grid_search = GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid,
            cv=5,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"\n✅ Best parameters: {grid_search.best_params_}")
        print(f"✅ Best CV AUC: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    else:
        print("⚠️ Hyperparameter tuning not performed for this model type")
        return best_model

# Tune model
tuned_model = tune_model(best_model_name, X_train_balanced, y_train_balanced)

# ============================================================================
# SECTION 10: FINAL EVALUATION
# ============================================================================

def final_evaluation(model, X_test, y_test):
    """
    Perform final evaluation with confusion matrix and classification report
    """
    print("\n" + "="*80)
    print("🎯 STEP 9: FINAL MODEL EVALUATION")
    print("="*80)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\n📊 Final Model Performance:")
    print(f"   {'='*40}")
    print(f"   Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"   Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"   F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"   ROC-AUC:   {roc_auc:.4f} ({roc_auc*100:.2f}%)")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n📊 Confusion Matrix:")
    print(f"   {'='*40}")
    print(f"   True Negatives (Correctly predicted no default):  {cm[0,0]}")
    print(f"   False Positives (Wrongly predicted default):      {cm[0,1]}")
    print(f"   False Negatives (Missed defaults):                {cm[1,0]}")
    print(f"   True Positives (Correctly predicted default):     {cm[1,1]}")
    
    # Plot confusion matrix and feature importance
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Confusion Matrix Heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    axes[0].set_xticklabels(['No Default', 'Default'])
    axes[0].set_yticklabels(['No Default', 'Default'])
    
    # Feature Importance (for Random Forest)
    if hasattr(model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        axes[1].barh(range(len(feature_importance)), feature_importance['importance'])
        axes[1].set_yticks(range(len(feature_importance)))
        axes[1].set_yticklabels(feature_importance['feature'])
        axes[1].set_title('Top 10 Most Important Risk Factors')
        axes[1].set_xlabel('Importance Score')
        axes[1].invert_yaxis()
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(OUTPUTS_DIR, 'final_evaluation.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Evaluation plots saved to: {plot_path}")
    
    plt.show()
    
    # Classification Report
    print(f"\n📋 Detailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Default', 'Default']))
    
    return y_pred, y_pred_proba

# Final evaluation
y_pred_final, y_pred_proba_final = final_evaluation(tuned_model, X_test, y_test)

# ============================================================================
# SECTION 11: RISK SCORING & BUSINESS INSIGHTS
# ============================================================================

def generate_risk_scores(model, X_test, y_test, y_pred_proba):
    """
    Generate risk scores and business insights
    """
    print("\n" + "="*80)
    print("💡 STEP 10: RISK SCORING & BUSINESS INSIGHTS")
    print("="*80)
    
    # Create risk score (0-100 scale)
    risk_scores = (y_pred_proba * 100).astype(int)
    
    # Categorize risk levels
    risk_categories = pd.cut(risk_scores, 
                             bins=[0, 30, 50, 70, 100],
                             labels=['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk'])
    
    # Identify high-risk applicants
    high_risk_indices = np.where(y_pred_proba > 0.5)[0]
    
    print(f"\n🔴 Risk Assessment Summary:")
    print(f"   {'='*50}")
    print(f"   Total applicants evaluated: {len(y_test)}")
    print(f"   High-risk applicants (>50% default probability): {len(high_risk_indices)}")
    print(f"   High-risk percentage: {len(high_risk_indices)/len(y_test)*100:.2f}%")
    
    print(f"\n📊 Risk Level Distribution:")
    risk_counts = risk_categories.value_counts()
    for level, count in risk_counts.items():
        print(f"   {level}: {count} applicants ({count/len(y_test)*100:.1f}%)")
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'applicant_id': range(len(y_test)),
        'actual_default': y_test.values,
        'predicted_default': y_pred_final,
        'default_probability': y_pred_proba,
        'risk_score': risk_scores,
        'risk_category': risk_categories
    })
    
    # Save predictions
    predictions_path = os.path.join(OUTPUTS_DIR, 'risk_assessment_results.csv')
    results_df.to_csv(predictions_path, index=False)
    print(f"\n✅ Risk assessment results saved to: {predictions_path}")
    
    # Business recommendations
    print(f"\n💡 BUSINESS RECOMMENDATIONS:")
    print(f"   {'='*50}")
    print(f"   1. 🚫 Reject or require collateral for {len(high_risk_indices)} high-risk applicants")
    print(f"   2. 📉 Offer higher interest rates for Medium-High risk applicants")
    print(f"   3. ✅ Fast-track approval for {risk_counts.get('Low Risk', 0)} low-risk applicants")
    print(f"   4. 🎯 Focus on reducing false negatives (missed defaults): {cm[1,0]}")
    print(f"   5. 💰 Potential loss prevented: ${cm[1,1] * 25000:,.0f} (assuming $25k avg loan)")
    
    # Calculate potential savings
    avg_loan_amount = 25000
    correctly_identified_defaults = cm[1,1]
    potential_savings = correctly_identified_defaults * avg_loan_amount
    print(f"\n💰 Estimated Loss Prevention:")
    print(f"   Correctly identified risky loans: {correctly_identified_defaults}")
    print(f"   Potential savings: ${potential_savings:,.0f}")
    
    return results_df

# Generate risk scores
results_df = generate_risk_scores(tuned_model, X_test, y_test, y_pred_proba_final)

# ============================================================================
# SECTION 12: SAVE MODEL AND ARTIFACTS
# ============================================================================

def save_artifacts(model, scaler, label_encoders):
    """
    Save model and preprocessing artifacts
    """
    print("\n" + "="*80)
    print("💾 STEP 11: SAVING MODEL AND ARTIFACTS")
    print("="*80)
    
    # Save model
    model_path = os.path.join(MODELS_DIR, 'credit_risk_model.pkl')
    joblib.dump(model, model_path)
    print(f"✅ Model saved to: {model_path}")
    
    # Save scaler
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"✅ Scaler saved to: {scaler_path}")
    
    # Save label encoders
    encoders_path = os.path.join(MODELS_DIR, 'label_encoders.pkl')
    joblib.dump(label_encoders, encoders_path)
    print(f"✅ Label encoders saved to: {encoders_path}")
    
    # Save performance summary
    summary = {
        'best_model': best_model_name,
        'accuracy': accuracy_score(y_test, y_pred_final),
        'precision': precision_score(y_test, y_pred_final),
        'recall': recall_score(y_test, y_pred_final),
        'f1_score': f1_score(y_test, y_pred_final),
        'roc_auc': roc_auc_score(y_test, y_pred_proba_final),
        'default_rate': y_test.mean(),
        'high_risk_applicants': len(np.where(y_pred_proba_final > 0.5)[0]),
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    summary_df = pd.DataFrame([summary])
    summary_path = os.path.join(OUTPUTS_DIR, 'performance_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"✅ Performance summary saved to: {summary_path}")

# Save artifacts
save_artifacts(tuned_model, scaler, label_encoders)

# ============================================================================
# SECTION 13: PROJECT SUMMARY
# ============================================================================

print("\n" + "="*80)
print("✅ PROJECT 2: CREDIT RISK ASSESSMENT - COMPLETED SUCCESSFULLY!")
print("="*80)
print("\n📁 PROJECT STRUCTURE:")
print("   Project_2_Credit_Risk/")
print("   ├── credit_risk_assessment.py   # Main script")
print("   ├── requirements.txt             # Dependencies")
print("   ├── README.md                    # Documentation")
print("   ├── data/                        # Loan data")
print("   │   └── loan_data.csv")
print("   ├── models/                      # Saved models")
print("   │   ├── credit_risk_model.pkl")
print("   │   ├── scaler.pkl")
print("   │   └── label_encoders.pkl")
print("   ├── outputs/                     # Results")
print("   │   ├── risk_assessment_results.csv")
print("   │   ├── model_comparison.png")
print("   │   ├── final_evaluation.png")
print("   │   └── performance_summary.csv")
print("   └── visualizations/              # EDA plots")
print("       └── eda_analysis.png")
print("\n🚀 KEY ACHIEVEMENTS:")
print(f"   ✅ Best Model: {best_model_name}")
print(f"   ✅ F1-Score: {best_results['f1']:.4f}")
print(f"   ✅ ROC-AUC: {best_results['roc_auc']:.4f}")
print(f"   ✅ High-risk applicants identified: {len(np.where(y_pred_proba_final > 0.5)[0])}")
print("\n💡 BUSINESS VALUE:")
print("   - Reduced default risk by identifying high-risk applicants")
print(f"   - Potential savings: ${cm[1,1] * 25000:,.0f} in prevented defaults")
print("   - Faster loan approval for low-risk customers")
print("="*80)