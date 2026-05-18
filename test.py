import requests
import json

# The URL of your local FastAPI server
url = "http://localhost:8000/predict"

# The input data for the prediction, matching the Pydantic model
payload = {
  "product_id": 789,
  "defect_type": "scratch",
  "defect_location": "screen",
  "inspection_method": "visual",
  "repair_cost": 75.25,
  "defect_date": "2026-05-22"
}

# Set the headers to specify that you're sending JSON
headers = {
    'Content-Type': 'application/json',
    'accept': 'application/json'
}

# Send the POST request
try:
    response = requests.post(url, data=json.dumps(payload), headers=headers)

    # Check if the request was successful
    if response.status_code == 200:
        prediction_data = response.json()
        print(f"Successfully received prediction.")
        print(f"Predicted Severity: {prediction_data['severity']}")
    else:
        print(f"Request failed with status code: {response.status_code}")
        print(f"Response: {response.text}")

except requests.exceptions.ConnectionError as e:
    print(f"Could not connect to the server at {url}. Please ensure the API is running.")

