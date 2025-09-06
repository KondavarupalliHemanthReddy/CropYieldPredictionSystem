'''import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import r2_score,mean_squared_error

crop_dataset = pd.read_csv('Dataset/Dataset.csv')
crop_dataset.fillna(0, inplace = True)
crop_dataset['Production'] = crop_dataset['Production'].astype(np.int64)

le = LabelEncoder()
crop_dataset['State_Name'] = pd.Series(le.fit_transform(crop_dataset['State_Name']))
crop_dataset['District_Name'] = pd.Series(le.fit_transform(crop_dataset['District_Name']))
crop_dataset['Season'] = pd.Series(le.fit_transform(crop_dataset['Season']))
crop_dataset['Crop'] = pd.Series(le.fit_transform(crop_dataset['Crop']))
crop_datasets = crop_dataset.values
cols = crop_datasets.shape[1]-1
X = crop_datasets[:,0:cols]
Y = crop_datasets[:,cols]
Y = Y.astype('uint8')

X = normalize(X)

#X = X.reshape(-1, 1)
#Y = Y.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

print(X)
print(Y)
clf = DecisionTreeRegressor(max_depth=100,random_state=0,max_leaf_nodes=20,max_features=5,splitter="random")
clf.fit(X,Y)
predict = clf.predict(X_test)
print(predict)
#score = clf.score(predict,Y)
#print(score)

test = pd.read_csv('Dataset/test.csv')
test.fillna(0, inplace = True)
test['State_Name'] = pd.Series(le.fit_transform(test['State_Name']))
test['District_Name'] = pd.Series(le.fit_transform(test['District_Name']))
test['Season'] = pd.Series(le.fit_transform(test['Season']))
test['Crop'] = pd.Series(le.fit_transform(test['Crop']))
test = test.values
test = normalize(test)
cols = test.shape[1]
test = test[:,0:cols]
print(clf.predict(test))

mse = mean_squared_error(predict,y_test)
rmse = np.sqrt(mse);
print(rmse)


#https://github.com/hajir-almahdi/Machine-Learning-Capstone-Project/blob/master/yield_prediction_model.ipynb'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV

# Load and preprocess data
def load_data(filepath):
    df = pd.read_csv(filepath)
    df.fillna(0, inplace=True)
    df['Production'] = df['Production'].astype(np.int64)
    return df

# Enhanced preprocessing
def preprocess_data(df):
    # Separate features and target
    X = df.drop('Production', axis=1)
    y = df['Production']
    
    # Handle categorical features
    categorical_cols = ['State_Name', 'District_Name', 'Season', 'Crop']
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    return X, y

# Model training and evaluation
def train_and_evaluate(X, y):
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        
        results[name] = {
            'RMSE': rmse,
            'R2': r2,
            'MAE': mae,
            'CV R2 Mean': cv_scores.mean(),
            'CV R2 Std': cv_scores.std()
        }
        
        # Plot feature importance for tree-based models
        if hasattr(model, 'feature_importances_'):
            plot_feature_importance(model, X.columns, name)
    
    return results, models

def plot_feature_importance(model, feature_names, model_name):
    importances = model.feature_importances_
    indices = np.argsort(importances)[-10:]  # Top 10 features
    
    plt.figure(figsize=(10, 6))
    plt.title(f'Feature Importances - {model_name}')
    plt.barh(range(len(indices)), importances[indices], color='b', align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Relative Importance')
    plt.tight_layout()
    plt.savefig(f'{model_name}_feature_importance.png')
    plt.close()

def print_results(results):
    print("\nModel Performance Comparison:")
    print("{:<20} {:<10} {:<10} {:<10} {:<15} {:<15}".format(
        'Model', 'RMSE', 'R2', 'MAE', 'CV R2 (Mean)', 'CV R2 (Std)'))
    
    for name, metrics in results.items():
        print("{:<20} {:<10.2f} {:<10.2f} {:<10.2f} {:<15.2f} {:<15.2f}".format(
            name,
            metrics['RMSE'],
            metrics['R2'],
            metrics['MAE'],
            metrics['CV R2 Mean'],
            metrics['CV R2 Std']
        ))

def predict_new_data(models, scaler, test_filepath, train_columns):
    test_df = pd.read_csv(test_filepath)
    test_df.fillna(0, inplace=True)
    
    # Preprocess test data same as training
    categorical_cols = ['State_Name', 'District_Name', 'Season', 'Crop']
    test_df = pd.get_dummies(test_df, columns=categorical_cols, drop_first=True)
    
    # Ensure same columns as training
    for col in train_columns:
        if col not in test_df.columns:
            test_df[col] = 0
    
    test_df = test_df[train_columns]
    X_test = scaler.transform(test_df)
    
    # Use best model (Random Forest in this case)
    best_model = models['Random Forest']
    predictions = best_model.predict(X_test)
    
    return predictions

if __name__ == "__main__":
    # Load and preprocess data
    df = load_data('Dataset/Dataset.csv')
    X, y = preprocess_data(df)
    
    # Train and evaluate models
    results, models = train_and_evaluate(X, y)
    print_results(results)
    
    # Predict on new data
    predictions = predict_new_data(models, scaler, 'Dataset/test.csv', X.columns)
    print("\nPredictions on test data:")
    for i, pred in enumerate(predictions):
        print(f"Record {i+1}: Predicted Production = {pred:.2f} KGs")
    
    # Plot actual vs predicted for the best model
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_test = scaler.fit_transform(X_test)
    best_pred = models['Random Forest'].predict(X_test)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, best_pred, alpha=0.5)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--')
    plt.xlabel('Actual Production')
    plt.ylabel('Predicted Production')
    plt.title('Actual vs Predicted Production (Random Forest)')
    plt.savefig('actual_vs_predicted.png')
    plt.show()
