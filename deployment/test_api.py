import requests
import json

# Test data
test_data = {
    "character_id": 1,
    "character_name": "Jon Snow",
    "region": "The North",
    "primary_role": "Commander",
    "alignment": "Lawful Good",
    "status": "Alive",
    "species": "Human",
    "honour_1to5": 4,
    "ruthlessness_1to5": 2,
    "intelligence_1to5": 3,
    "combat_skill_1to5": 4,
    "diplomacy_1to5": 3,
    "leadership_1to5": 4,
    "trait_strategic": False,
    "trait_impulsive": False,
    "trait_charismatic": False,
    "trait_vengeful": False,
    "trait_loyal": True,
    "trait_scheming": False,
    "feature_set_version": "v1.0"
}

# Make prediction request
response = requests.post("http://127.0.0.1:8000/predict", json=test_data)

print("Status Code:", response.status_code)
print("\nResponse:")
print(json.dumps(response.json(), indent=2))
