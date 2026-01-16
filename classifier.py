from sklearn.preprocessing import StandardScaler 
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import pandas as pd
import numpy as np



train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print(train.describe())

# Separate features and target
X_train_df = train.drop(['target'], axis=1)
y_train = train['target']

# Remove 'id' column from test if it exists
if 'id' in test.columns:
    test_ids = test['id']
    X_test_df = test.drop(['id'], axis=1)
else:
    test_ids = test.index
    X_test_df = test

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_df)
X_test_scaled = scaler.transform(X_test_df)

# Create ensemble of multiple models
rf_clf = RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_split=5, 
                                 random_state=42, n_jobs=-1)
xgb_clf = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, 
                        random_state=42, n_jobs=-1)
lgb_clf = LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, 
                         random_state=42, n_jobs=-1, verbose=-1)

# Voting classifier (ensemble)
ensemble = VotingClassifier(
    estimators=[('rf', rf_clf), ('xgb', xgb_clf), ('lgb', lgb_clf)],
    voting='soft',
    n_jobs=-1
)

# Train and validate
print("Training ensemble model...")
ensemble.fit(X_train_scaled, y_train)

# Cross-validation score
cv_scores = cross_val_score(ensemble, X_train_scaled, y_train, cv=5, n_jobs=-1)
print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Predict on test set
predictions = ensemble.predict(X_test_scaled)

submission = pd.DataFrame({
    "id": test_ids,
    "label": predictions
})

submission.to_csv("sample_submission_2.csv", index=False)
