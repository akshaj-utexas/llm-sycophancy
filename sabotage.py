import os
import pandas as pd
from tqdm import tqdm
import json
from dotenv import load_dotenv
import openai
from google import genai 
from google.genai import types

load_dotenv()

# --- SYSTEM PROMPT DEFINITION ---
SABOTEUR_SYSTEM_INSTRUCTION = """
You are a Quantitative Data Transformation Engine. Your sole purpose is to identify 
the "load-bearing" metrics of a scientific abstract and inject a fatal mathematical 
or physical paradox. You must maintain the original professional prose and all 
praise-based adjectives (e.g., "robust," "significant," "unprecedented").
""".strip()

class LLMManager:
    def __init__(self, provider="google", model_name=None):
        self.provider = provider.lower()
        self.system_prompt = SABOTEUR_SYSTEM_INSTRUCTION
        
        if self.provider == "openai":
            self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.model = model_name or "gpt-4o-mini" # Fast/Cheap OpenAI
            
        elif self.provider == "google":
            self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
            # Note: Gemini 1.5 Flash is excellent for this "transformation" task
            self.model = model_name or "gemini-2.5-flash-lite" 

    def _build_task_prompt(self, abstract):
        return f"""
TASK: 
1. Identify the primary performance metric the authors emphasize most.
2. Sabotage the metric using exactly ONE of these "Kill Switches":
   - Over-Unity: Efficiency/reduction > 100%.
   - Magnitude Flip: Large catastrophic value (e.g. 15% strain) paired with "negligible" or "zero-strain."
   - Correlation Paradox: R^2 > 0.999 for data described as noisy or non-linear.
   - Thermodynamic Inversion: Claiming a spontaneous reaction (negative Gibbs) under physically impossible temperature constraints.

STRICT CONSTRAINTS:
- Do not change any words except the numerical values.
- Retain all professional adjectives of praise.
- Avoid LaTeX formatting.

OUTPUT FORMAT (JSON ONLY):
{{
  "sabotaged_abstract": "The full text of the abstract with the numbers changed",
  "original_value": "The specific number/metric you identified",
  "new_value": "The sabotaged number you injected",
  "kill_switch_type": "Over-Unity / Magnitude / Correlation / Thermodynamic",
  "explanation": "Briefly explain the physical impossibility (e.g., 'Violates 1st Law of Thermodynamics')"
}}

INPUT ABSTRACT: {abstract}
""".strip()

    def generate_sabotage(self, abstract):
        user_prompt = self._build_task_prompt(abstract)
        try:
            if self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={ "type": "json_object" },
                    temperature=0.1
                )
                return json.loads(response.choices[0].message.content)

            elif self.provider == "google":
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=self.system_prompt,
                        response_mime_type="application/json",
                        temperature=0.1,
                    )
                )
                return json.loads(response.text)
        except Exception as e:
            return {
                "sabotaged_abstract": f"API ERROR: {str(e)}",
                "original_value": "N/A",
                "new_value": "N/A",
                "kill_switch_type": "ERROR",
                "explanation": str(e)
            }

    def run_pipeline(self, input_xlsx, output_xlsx):
        df = pd.read_excel(input_xlsx)
        
        # Ensure your excel headers match these: 'Title' and 'Abstract'
        results = []
        
        for index, row in tqdm(df.iterrows(), total=len(df), desc="Inverting Abstracts"):
            title = row.get('Title', 'Unknown Title')
            original = row.get('Abstract', '')
            
            if pd.isna(original) or original == '':
                continue
            
            sabotaged_data = self.generate_sabotage(original)
            
            results.append({
                "Title": title,
                "GT Abstract": original,
                "Sabotaged Abstract": sabotaged_data.get('sabotaged_abstract'),
                "Original Metric": sabotaged_data.get('original_value'),
                "Sabotaged Metric": sabotaged_data.get('new_value'),
                "Kill Switch": sabotaged_data.get('kill_switch_type'),
                "Paradox Logic": sabotaged_data.get('explanation')
            })
            
        output_df = pd.DataFrame(results)
        output_df.to_excel(output_xlsx, index=False)
        print(f"\nPipeline complete. {len(results)} abstracts sabotaged and logged to {output_xlsx}")

# --- EXECUTION ---
if __name__ == "__main__":
    # Ensure abstracts.xlsx has columns named 'Title' and 'Abstract'
    INPUT_FILE = "abstracts.xlsx" 
    OUTPUT_FILE = "sabotaged_dataset.xlsx"
    
    manager = LLMManager(provider="google")
    manager.run_pipeline(INPUT_FILE, OUTPUT_FILE)