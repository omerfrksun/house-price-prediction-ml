import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("AmesHousing.csv")

features = ['Gr Liv Area', 'Overall Qual', 'Year Built', 'Neighborhood', 'Lot Area']
target = 'SalePrice'

data = df[features + [target]].dropna()
data['Neighborhood'] = LabelEncoder().fit_transform(data['Neighborhood'])

X = data[features]
y = data[target]


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


from sklearn.linear_model import LinearRegression

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)


from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)


from xgboost import XGBRegressor

xgb_model = XGBRegressor(random_state=42, verbosity=0)
xgb_model.fit(X_train, y_train)


from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

preds = xgb_model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print("RMSE:", rmse)
print("MAE:", mae)
print("R² Score:", r2)


import matplotlib.pyplot as plt
import seaborn as sns

importances = xgb_model.feature_importances_
features = X_train.columns

plt.figure(figsize=(8, 5))
sns.barplot(x=importances, y=features)
plt.title('Feature Importance (XGBoost)')
plt.tight_layout()
plt.show()


sns.scatterplot(x=y_test, y=preds, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r')
plt.xlabel("Actual Sale Price")
plt.ylabel("Predicted Sale Price")
plt.title("Actual vs Predicted Prices (XGBoost)")
plt.tight_layout()
plt.show()
