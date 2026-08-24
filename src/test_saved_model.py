import joblib
import pandas as pd

MODEL_PATH = "models/return_risk_model.pkl"

print("Loading saved model...")

artifact = joblib.load(MODEL_PATH)

print("Model loaded successfully!")
print("Artifact type:", type(artifact))

# Our saved artifact contains the model and t*_rf
model = artifact["model"]
t_rf = artifact["t_rf"]

print("Model type:", type(model))
print("t*_rf:", t_rf)

# Load a few real orders
df = pd.read_csv("orders_dataset.csv")

X = df.drop(columns=["order_id", "returned"])

# Take first 5 orders
sample = X.head(5)

# Generate probabilities
probabilities = model.predict_proba(sample)[:, 1]

print("\nTest predictions:")
for i, probability in enumerate(probabilities, start=1):
    print(
        f"Order {i}: "
        f"return_probability={probability:.4f}"
    )

print("\nNumber of predictions:", len(probabilities))
print("\nSaved model test PASSED!")