import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load the dataset
df = pd.read_csv('data/Housing.csv')

# Convert categorical variables to numerical using one-hot encoding
categorical_features = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']
df_encoded = pd.get_dummies(df, columns=categorical_features, drop_first=True)

# Define features (X) and target (y)
features = [col for col in df_encoded.columns if col != 'price']
X = df_encoded[features]
y = df_encoded['price']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error: {mse}')

# Get user input for house features
try:
    print("\nEnter the details for the house you want to predict the price for:")
    area = float(input("Area (in square feet): "))
    bedrooms = int(input("Bedrooms: "))
    bathrooms = float(input("Bathrooms: "))
    stories = int(input("Stories: "))
    mainroad = 1 if input("Is it on the main road? (yes/no): ").lower() == 'yes' else 0
    guestroom = 1 if input("Does it have a guest room? (yes/no): ").lower() == 'yes' else 0
    basement = 1 if input("Does it have a basement? (yes/no): ").lower() == 'yes' else 0
    hotwaterheating = 1 if input("Does it have hot water heating? (yes/no): ").lower() == 'yes' else 0
    airconditioning = 1 if input("Does it have air conditioning? (yes/no): ").lower() == 'yes' else 0
    parking = int(input("Parking spaces: "))
    prefarea = 1 if input("Is it in a preferred area? (yes/no): ").lower() == 'yes' else 0
    
    furnishingstatus = input("Furnishing status (furnished/semi-furnished/unfurnished): ").lower()
    furnishingstatus_semi_furnished = 1 if furnishingstatus == 'semi-furnished' else 0
    furnishingstatus_unfurnished = 1 if furnishingstatus == 'unfurnished' else 0

except ValueError:
    print("Invalid input. Please enter valid values.")
    exit()

# Create a DataFrame for the new house
new_house_data = {
    'area': [area],
    'bedrooms': [bedrooms],
    'bathrooms': [bathrooms],
    'stories': [stories],
    'parking': [parking],
    'mainroad_yes': [mainroad],
    'guestroom_yes': [guestroom],
    'basement_yes': [basement],
    'hotwaterheating_yes': [hotwaterheating],
    'airconditioning_yes': [airconditioning],
    'prefarea_yes': [prefarea],
    'furnishingstatus_semi-furnished': [furnishingstatus_semi_furnished],
    'furnishingstatus_unfurnished': [furnishingstatus_unfurnished]
}

# Ensure the column order is the same as in the training data
new_house_df = pd.DataFrame(new_house_data, columns=X.columns)
new_house_df.fillna(0, inplace=True)


# Predict the price
predicted_price = model.predict(new_house_df)
print(f'\nPredicted price for the house: ${predicted_price[0]:,.2f}')

