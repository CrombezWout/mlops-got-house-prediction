import gradio as gr
import joblib
import pandas as pd
from pathlib import Path

# Load the trained model
model_path = Path(__file__).parent / "got-house-model" / "model_output" / "model.joblib"
model = joblib.load(model_path)

def predict_house(
    character_id,
    character_name,
    region,
    primary_role,
    alignment,
    status,
    species,
    honour,
    ruthlessness,
    intelligence,
    combat_skill,
    diplomacy,
    leadership,
    trait_strategic,
    trait_impulsive,
    trait_charismatic,
    trait_vengeful,
    trait_loyal,
    trait_scheming,
    feature_set_version
):
    # Create input data
    input_data = pd.DataFrame([{
        'character_id': character_id,
        'character_name': character_name,
        'region': region,
        'primary_role': primary_role,
        'alignment': alignment,
        'status': status,
        'species': species,
        'honour_1to5': honour,
        'ruthlessness_1to5': ruthlessness,
        'intelligence_1to5': intelligence,
        'combat_skill_1to5': combat_skill,
        'diplomacy_1to5': diplomacy,
        'leadership_1to5': leadership,
        'trait_strategic': trait_strategic,
        'trait_impulsive': trait_impulsive,
        'trait_charismatic': trait_charismatic,
        'trait_vengeful': trait_vengeful,
        'trait_loyal': trait_loyal,
        'trait_scheming': trait_scheming,
        'feature_set_version': feature_set_version
    }])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    confidence = float(max(probabilities))
    
    # Get all class probabilities
    classes = model.classes_
    prob_dict = {house: f"{prob:.2%}" for house, prob in zip(classes, probabilities)}
    
    result = f"🏰 **Predicted House: {prediction}**\n\n"
    result += f"**Confidence: {confidence:.2%}**\n\n"
    result += "**All House Probabilities:**\n"
    for house, prob in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
        result += f"- {house}: {prob}\n"
    
    return result

# Create Gradio interface
with gr.Blocks(title="Game of Thrones House Predictor", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🐉 Game of Thrones House Predictor
    ### Predict which House a character belongs to based on their attributes
    """)
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Character Information")
            character_id = gr.Number(label="Character ID", value=1)
            character_name = gr.Textbox(label="Character Name", value="Jon Snow")
            region = gr.Dropdown(
                label="Region",
                choices=["The North", "The Westerlands", "The Riverlands", "The Vale", 
                        "The Reach", "The Stormlands", "Dorne", "The Iron Islands", "Essos"],
                value="The North"
            )
            primary_role = gr.Dropdown(
                label="Primary Role",
                choices=["Commander", "Queen", "King", "Lord", "Knight", "Advisor", 
                        "Warrior", "Diplomat", "Scholar"],
                value="Commander"
            )
            alignment = gr.Dropdown(
                label="Alignment",
                choices=["Lawful Good", "Neutral Good", "Chaotic Good", 
                        "Lawful Neutral", "True Neutral", "Chaotic Neutral",
                        "Lawful Evil", "Neutral Evil", "Chaotic Evil"],
                value="Lawful Good"
            )
            status = gr.Dropdown(label="Status", choices=["Alive", "Dead", "Unknown"], value="Alive")
            species = gr.Dropdown(label="Species", choices=["Human", "White Walker", "Giant", "Other"], value="Human")
            
        with gr.Column():
            gr.Markdown("### Skills & Traits")
            honour = gr.Slider(label="Honour (1-5)", minimum=1, maximum=5, step=1, value=5)
            ruthlessness = gr.Slider(label="Ruthlessness (1-5)", minimum=1, maximum=5, step=1, value=2)
            intelligence = gr.Slider(label="Intelligence (1-5)", minimum=1, maximum=5, step=1, value=4)
            combat_skill = gr.Slider(label="Combat Skill (1-5)", minimum=1, maximum=5, step=1, value=5)
            diplomacy = gr.Slider(label="Diplomacy (1-5)", minimum=1, maximum=5, step=1, value=3)
            leadership = gr.Slider(label="Leadership (1-5)", minimum=1, maximum=5, step=1, value=5)
            
            gr.Markdown("### Personality Traits")
            with gr.Row():
                trait_strategic = gr.Checkbox(label="Strategic", value=True)
                trait_impulsive = gr.Checkbox(label="Impulsive", value=False)
            with gr.Row():
                trait_charismatic = gr.Checkbox(label="Charismatic", value=True)
                trait_vengeful = gr.Checkbox(label="Vengeful", value=False)
            with gr.Row():
                trait_loyal = gr.Checkbox(label="Loyal", value=True)
                trait_scheming = gr.Checkbox(label="Scheming", value=False)
            
            feature_set_version = gr.Textbox(label="Feature Set Version", value="v1.0")
    
    predict_btn = gr.Button("🔮 Predict House", variant="primary", size="lg")
    
    with gr.Row():
        output = gr.Markdown(label="Prediction Result")
    
    predict_btn.click(
        fn=predict_house,
        inputs=[
            character_id, character_name, region, primary_role, alignment,
            status, species, honour, ruthlessness, intelligence, combat_skill,
            diplomacy, leadership, trait_strategic, trait_impulsive,
            trait_charismatic, trait_vengeful, trait_loyal, trait_scheming,
            feature_set_version
        ],
        outputs=output
    )
    
    gr.Markdown("""
    ---
    ### Example Characters to Try:
    - **Jon Snow** (Stark): High honour, combat, leadership, loyal
    - **Cersei Lannister**: Low honour, high ruthlessness, scheming, vengeful
    - **Daenerys Targaryen**: High leadership, charismatic, impulsive
    """)

if __name__ == "__main__":
    demo.launch(server_port=7860, share=False)
