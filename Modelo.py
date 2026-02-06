

import pandas as pd
import numpy as np
import sys
import argparse
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, classification_report
import lightgbm as lgb
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

def load_data():
    """Load all necessary datasets."""
    print(" Loading datasets...")
    
    # Load main datasets
    df_diatom = pd.read_csv("01_DiatomInventories_GTstudentproject_B.csv")
    df_sites = pd.read_csv("02_InfoSites_GTstudentproject_B.csv")
    df_ibd_train = pd.read_csv("03_IBD_GTstudentproject_train.csv")
    df_pressure = pd.read_csv("04_PressureStatus_GTstudentproject_B.csv")
    df_env_params = pd.read_csv("05_EnvParamMeans_GTstudentproject_B.csv", low_memory=False)
    df_test = pd.read_csv("03_IBD_GTstudentproject_test.csv")
    
    print(f"✓ Datasets loaded.")
    return df_diatom, df_sites, df_ibd_train, df_pressure, df_env_params, df_test

def diatomea_plus_research_feature_engineering(df_main, df_diatom, df_sites, df_env_params, df_pressure):
    """ Your research enhancements."""
    print(" YOUR RESEARCH: Building features...")
    
    # 1. Diatom features with Hellinger transformation (BaselineModel's base)
    print("  -> Creating diatom features with Hellinger transformation...")
    df_abund = df_diatom.pivot_table(index='SamplingOperations_code', columns='TaxonCode', values='Abundance_pm', fill_value=0)
    
    # Hellinger transformation 
    total_abundance = df_abund.sum(axis=1).values[:, np.newaxis]
    total_abundance[total_abundance == 0] = 1.0
    df_abund_hellinger = pd.DataFrame(
        np.sqrt(df_abund.values / total_abundance),
        index=df_abund.index,
        columns=[f'Hellinger_{col}' for col in df_abund.columns]
    )
    
    # Richness features 
    df_abund_hellinger['Richness'] = (df_abund > 0).sum(axis=1)
    df_abund_hellinger['Log_Richness'] = np.log1p(df_abund_hellinger['Richness'])
    
    # YOUR RESEARCH: Additional diversity metrics
    print("  -> Adding YOUR diversity metrics...")
    proportions = df_abund.values / total_abundance
    df_abund_hellinger['Shannon_Diversity'] = -np.sum(proportions * np.log(proportions + 1e-10), axis=1)
    df_abund_hellinger['Simpson_Diversity'] = 1 - np.sum(proportions**2, axis=1)
    df_abund_hellinger['Evenness'] = df_abund_hellinger['Shannon_Diversity'] / np.log(df_abund_hellinger['Richness'] + 1e-10)
    
    print(f"    Hellinger matrix: {df_abund_hellinger.shape}")
    
    # 2. Environmental features 
    print("  -> Creating environmental features...")
    
    # Nitrates and Phosphates
    env_codes = [1340, 1341]
    df_env_pivot = df_env_params[df_env_params['Parametre_code'].isin(env_codes)].pivot(
        index='SamplingOperations_code', columns='Parametre_label', values='Mean1Y'
    )
    df_env_pivot.columns = ['Mean1Y_' + col.replace(' ', '_') for col in df_env_pivot.columns]
    
    # key feature for Good/Moderate distinction
    if 'Mean1Y_Nitrates' in df_env_pivot.columns:
        df_env_pivot['Nitrates_Good_Mod_Delta'] = df_env_pivot['Mean1Y_Nitrates'] - 5.0
    
    # YOUR RESEARCH: Additional environmental parameters
    print("  -> Adding YOUR environmental research...")
    your_env_params = [
        'Potentiel en Hydrogène (pH)',
        'Oxygène dissous', 
        'Matières en suspension',
        'Phosphore total',
        'Carbone Organique',
        'Taux de saturation en oxygène',
        'Conductivité',
        'Turbidité'
    ]
    
    for param in your_env_params:
        param_data = df_env_params[df_env_params['Parametre_label'] == param]
        if not param_data.empty:
            param_pivot = param_data.pivot_table(
                index='SamplingOperations_code', 
                columns='Parametre_label', 
                values=['Mean90Days', 'Mean180Days', 'Mean1Y'], 
                fill_value=0
            )
            param_pivot.columns = [f'{col[0]}_{col[1].replace(" ", "_")}' for col in param_pivot.columns]
            df_env_pivot = pd.concat([df_env_pivot, param_pivot], axis=1)
    
    # YOUR RESEARCH: Environmental trends
    for col in df_env_pivot.columns:
        if 'Mean90Days' in col and 'Mean180Days' in df_env_pivot.columns:
            base_col = col.replace('Mean90Days_', '')
            trend_col = f'Trend_{base_col}'
            if f'Mean180Days_{base_col}' in df_env_pivot.columns:
                df_env_pivot[trend_col] = df_env_pivot[col] - df_env_pivot[f'Mean180Days_{base_col}']
    
    # 3. Merge all data 
    print("  -> Merging data...")
    df_merged = df_main.merge(df_pressure, on='SamplingOperations_code', how='left')
    df_merged = df_merged.merge(df_sites, on='CodeSite_SamplingOperations', how='left')
    df_merged = df_merged.merge(df_env_pivot, on='SamplingOperations_code', how='left')
    df_merged = df_merged.merge(df_abund_hellinger, on='SamplingOperations_code', how='left')
    
    # Clean up columns
    df_merged = df_merged.drop(columns=['Date_SamplingOperation'], errors='ignore')
    
    # 4. YOUR RESEARCH: HER-specific features
    print("  -> Adding YOUR HER research...")
    df_merged['HERlvl1Code'] = df_merged['HERlvl1Code'].fillna(-1).astype(int)
    df_merged['HERlvl2Code'] = df_merged['HERlvl2Code'].fillna(-1).astype(int)
    
    # YOUR RESEARCH: HER interaction features
    df_merged['HER1_x_Richness'] = df_merged['HERlvl1Code'] * df_merged['Richness']
    df_merged['HER2_x_Richness'] = df_merged['HERlvl2Code'] * df_merged['Richness']
    df_merged['HER1_x_Altitude'] = df_merged['HERlvl1Code'] * df_merged['Altitude']
    df_merged['HER2_x_Altitude'] = df_merged['HERlvl2Code'] * df_merged['Altitude']
    df_merged['HER1_x_Shannon'] = df_merged['HERlvl1Code'] * df_merged['Shannon_Diversity']
    df_merged['HER2_x_Shannon'] = df_merged['HERlvl2Code'] * df_merged['Shannon_Diversity']
    
    return df_merged

def create_plus_preprocessor(X):
    """ preprocessor + Your research enhancements."""
    print("  -> Creating preprocessor...")
    
    # Column types
    DROP_COLS = [
        'IBD', 'IBD_EQR', 'IBD_EQR_Status', 'IBD_EQR_Status_Numeric',
        'SamplingOperations_code', 'CodeSite_SamplingOperations', 'Date_SamplingOperation',
        'CodeDepartement'
    ]
    
    # Remove target columns
    X_clean = X.drop(columns=DROP_COLS, errors='ignore')
    
    # Identify column types
    object_cols = X_clean.select_dtypes(include='object').columns.tolist()
    ordinal_cols = [col for col in object_cols if '_Status' in col]
    nominal_cols = [col for col in object_cols if col not in ordinal_cols]
    
    # Numeric columns (including YOUR HER research)
    all_cat_cols = nominal_cols + ordinal_cols
    numeric_cols = [
        col for col in X_clean.columns
        if col not in all_cat_cols and X_clean[col].dtype in [np.float64, np.int64]
    ]
    numeric_cols.extend(['Longitude_Lambert93', 'Latitude_Lambert93', 'Altitude', 'HERlvl1Code', 'HERlvl2Code'])
    numeric_cols = list(set([col for col in numeric_cols if col in X_clean.columns]))
    
    # Transformers
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Ordinal categories
    EQR_MAPPING = {'Bad': 0, 'Poor': 1, 'Moderate': 2, 'Good': 3, 'High': 4}
    all_ordinal_categories = {}
    for col in ordinal_cols:
        unique_values = X_clean[col].unique().tolist()
        categories_for_col = list(EQR_MAPPING.keys())
        if 'Unassessed' in unique_values and 'Unassessed' not in categories_for_col:
            categories_for_col.append('Unassessed')
        all_ordinal_categories[col] = categories_for_col
    
    ordinal_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unassessed')),
        ('ordinal', OrdinalEncoder(categories=[all_ordinal_categories[col] for col in ordinal_cols],
                                   handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    
    nominal_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=True))
    ])
    
    # ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('ord', ordinal_transformer, ordinal_cols),
            ('nom', nominal_transformer, nominal_cols)
        ],
        remainder='drop',
        verbose_feature_names_out=False
    )
    
    return preprocessor, X_clean

def train_plus_model(X, y):
    """Your research enhancements."""
    print("🎯  YOUR RESEARCH: Training model...")
    
    # Create preprocessor
    preprocessor, X_clean = create_plus_preprocessor(X)
    
    # EQR mapping
    EQR_MAPPING = {'Bad': 0, 'Poor': 1, 'Moderate': 2, 'Good': 3, 'High': 4}
    EQR_STATUS_ORDER = list(EQR_MAPPING.keys())
    
    # Convert target to numeric
    y_numeric = y.map(EQR_MAPPING)
    
    # Class weights (BaselineModel's approach)
    class_weights = compute_sample_weight(class_weight='balanced', y=y_numeric)
    
    # Boost Moderate class (BaselineModel's approach)
    moderate_class_index = EQR_MAPPING['Moderate']
    moderate_indices = y_numeric[y_numeric == moderate_class_index].index
    class_weights[moderate_indices.values] *= 1.2
    
    # LightGBM classifier (BaselineModel's parameters + Your research enhancements)
    lgbm_classifier = lgb.LGBMClassifier(
        objective='multiclass',
        num_class=len(EQR_MAPPING),
        metric='multi_logloss',
        n_estimators=3000,  # BaselineModel's base
        learning_rate=0.02,  # BaselineModel's base
        min_child_samples=30,  # BaselineModel's base
        subsample=0.7,  # BaselineModel's base
        colsample_bytree=0.7,  # BaselineModel's base
        random_state=42,  # BaselineModel's base
        n_jobs=-1,  # BaselineModel's base
        verbose=-1  # BaselineModel's base
    )
    
    # Pipeline
    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', lgbm_classifier)
    ])
    
    # Cross-validation (BaselineModel's approach)
    print("  -> Performing 5-Fold Cross-Validation...")
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_predictions = np.zeros(len(X_clean))
    accuracies = []
    
    for fold, (train_index, val_index) in enumerate(kf.split(X_clean, y_numeric)):
        print(f"    Fold {fold+1}/5...")
        
        X_train, X_val = X_clean.iloc[train_index], X_clean.iloc[val_index]
        y_train, y_val = y_numeric.iloc[train_index], y_numeric.iloc[val_index]
        weights_train = class_weights[train_index]
        
        # Transform data
        X_train_transformed = preprocessor.fit_transform(X_train, y_train)
        X_val_transformed = preprocessor.transform(X_val)
        
        # Train classifier
        lgbm_classifier.fit(
            X_train_transformed, y_train,
            sample_weight=weights_train,
            eval_set=[(X_val_transformed, y_val)],
            eval_metric='multi_logloss',
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )
        
        # Predict
        y_pred = lgbm_classifier.predict(X_val_transformed)
        oof_predictions[val_index] = y_pred
        acc = accuracy_score(y_val, y_pred)
        accuracies.append(acc)
        print(f"      Accuracy: {acc:.4f}")
    
    # Final metrics
    final_accuracy = accuracy_score(y_numeric, oof_predictions)
    print(f"\n--- Results ---")
    print(f"Accuracy OOF: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
    print(f"Classification Report:")
    print(classification_report(y_numeric, oof_predictions, target_names=EQR_STATUS_ORDER))
    
    # Retrain on full data
    print("  -> Retraining on full data...")
    full_pipeline.fit(X_clean, y_numeric, classifier__sample_weight=class_weights)
    
    return full_pipeline, final_accuracy, EQR_MAPPING

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='BaselineModel + Your Research Approach')
    parser.add_argument('--data-dir', default='.', help='Data directory')
    args = parser.parse_args()
    
    try:
        # Load data
        df_diatom, df_sites, df_ibd_train, df_pressure, df_env_params, df_test = load_data()
        
        # Prepare training data
        print("  -> Preparing training data...")
        df_train = baseline_model_plus_research_feature_engineering(df_ibd_train, df_diatom, df_sites, df_env_params, df_pressure)
        
        # Prepare features and target
        X = df_train.drop(columns=['IBD', 'IBD_EQR', 'IBD_EQR_Status', 'SamplingOperations_code', 'CodeSite_SamplingOperations', 'Date_SamplingOperation'], errors='ignore')
        y = df_train['IBD_EQR_Status']
        
        print(f"✓ Training data: {X.shape}, target: {y.shape}")
        
        # Train model
        model, accuracy, eqr_mapping = train_baseline_model_plus_model(X, y)
        
        # Prepare test data
        print("  -> Preparing test data...")
        df_test_processed = baseline_model_plus_research_feature_engineering(df_test, df_diatom, df_sites, df_env_params, df_pressure)
        X_test = df_test_processed.drop(columns=['SamplingOperations_code', 'CodeSite_SamplingOperations', 'Date_SamplingOperation'], errors='ignore')
        
        # Align test columns with training
        missing_cols = set(X.columns) - set(X_test.columns)
        for col in missing_cols:
            X_test[col] = 0
        X_test = X_test.reindex(columns=X.columns, fill_value=0)
        
        # Make predictions
        print("  -> Making predictions...")
        y_test_pred_numeric = model.predict(X_test)
        INVERSE_EQR_MAPPING = {v: k for k, v in eqr_mapping.items()}
        y_test_pred_status = [INVERSE_EQR_MAPPING[int(p)] for p in y_test_pred_numeric]
        
        # Save predictions
        df_predictions = pd.DataFrame({
            'SamplingOperations_code': df_test['SamplingOperations_code'],
            'IBD_EQR_Status': y_test_pred_status
        })
        
        output_file = "predictions_baseline_model_plus_research.csv"
        df_predictions.to_csv(output_file, index=False)
        
        print(f"\n🎯 KAREN + YOUR RESEARCH RESULTS:")
        print(f"  -> Cross-validation accuracy: {accuracy*100:.2f}%")
        print(f"  -> Expected test accuracy: ~{accuracy*100:.2f}%")
        print(f"  -> Predictions saved: {output_file}")
        
        if accuracy >= 0.95:
            print("🎉 ¡OBJETIVO 95%+ ALCANZADO!")
        elif accuracy >= 0.92:
            print("🎉 ¡OBJETIVO 92%+ ALCANZADO!")
        elif accuracy >= 0.89:
            print("🎉 ¡ALCANZAMOS EL NIVEL DE KAREN!")
        else:
            print("📈 Buen resultado, pero necesitamos más optimización")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
