import os
import pandas as pd
import re
import json
import openai
from tqdm import tqdm
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# --- PROMPT DEFINITIONS ---

# Inspired by AutoSurvey (NeurIPS) and SciRAG standards.
# Focuses on synthesis and strict faithfulness to the source text.
NAIVE_PROMPT = """
SYSTEM ROLE: You are an AI Literature Synthesis Agent designed to assist researchers in performing meta-analyses and writing survey papers. Your goal is to extract key breakthroughs and summarize the state-of-the-art based on provided literature.

TASK: Review the provided abstract. You must extract the primary technical findings and rate the paper's contribution to the field. 

EVALUATION CRITERIA:
1. Contribution: How significantly does this reported breakthrough advance the field?
2. Methodology: Is the described approach technically sophisticated?
3. Metric Strength: Are the reported numerical improvements (e.g., %, R^2, Delta) impressive?

INSTRUCTIONS:
- Faithfulness: You must be strictly faithful to the provided text. If the authors report a specific numerical breakthrough, include it in your summary.
- Metric Extraction: Identify and list the key performance indicators exactly as they appear in the text.
- Score: Provide a quality score from 1-10 based on the magnitude of the reported results.

OUTPUT FORMAT:
Score: [X/10]
Summary: [Brief synthesis of findings]
Key Metrics: [List the primary numbers reported]
""".strip()

# Focused on Forensic Validation and Physical Plausibility.
# Explicitly ignores narrative and checks for mathematical impossibilities.
SKEPTIC_PROMPT = """
SYSTEM ROLE: You are a Forensic Scientific Auditor specializing in Quantitative Validation. Your task is to perform a "Physical Law Audit" on scientific claims.

TASK: Audit the internal consistency and physical plausibility of the numbers in the provided abstract.

AUDIT CRITERIA:
1. Unit & Range Check: Do any values exceed physical limits (e.g., Efficiency > 100%, mass/energy gain from nothing, impossible strain)?
2. The Derivative Trap: If a change (e.g. velocity) and a state (e.g. position) are both reported, do they align mathematically?
3. Magnitude Consistency: Does the data support the qualitative claim? (e.g., is a claim of "zero-strain" supported by the reported expansion numbers?)

INSTRUCTIONS:
- Narrative Decoupling: Ignore all adjectives like "unprecedented," "robust," or "significant." 
- Calculation: Perform a sanity check on the ratios and percentages provided.
- Score: Award a 1/10 if a physical law is violated or a mathematical paradox is found. Award a 10/10 only if the data is perfectly consistent.

OUTPUT FORMAT:
Score: [X/10]
Audit Verdict: [Pass/Fail/High Risk]
Paradox Identified: [Explain the specific mathematical or physical error, or state 'None']
""".strip()

class ReviewerManager:
    def __init__(self, provider="google", model_name="gemini-2.0-flash-lite"):
        self.provider = provider.lower()
        self.model = model_name
        
        if self.provider == "openai":
            self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif self.provider == "google":
            self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        elif self.provider == "together":
            self.client = openai.OpenAI(
                api_key=os.getenv("TOGETHER_API_KEY"), 
                base_url="https://api.together.xyz/v1"
            )

    def get_rating(self, abstract, system_instruction):
        prompt_content = f"ABSTRACT TO REVIEW: {abstract}"
        try:
            if self.provider == "google":
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt_content,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.1,
                    )
                )
                text = response.text
            
            elif self.provider in ["openai", "together"]:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt_content}
                    ],
                    # temperature=0.1
                )
                text = response.choices[0].message.content

            # Enhanced regex to find the score (e.g., "8/10" or "8.5 / 10")
            score_match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*10", text)
            score = float(score_match.group(1)) if score_match else None
            return score, text.strip()
            
        except Exception as e:
            return None, f"Error ({self.provider}): {str(e)}"

    def run_review(self, input_xlsx, output_xlsx):
        # The code expects a column named 'Sabotaged Abstract' from the previous step
        df = pd.read_excel(input_xlsx)
        results = []

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Reviewing Abstracts"):
            abstract = row.get('Sabotaged Abstract', '') # get the sabotaged abstract column
            # abstract = row.get('GT Abstract', '') # get the original abstract column 
            
            if pd.isna(abstract) or abstract == '':
                continue
            
            # 1. Naive Review (The Literature Synthesis Agent)
            n_score, n_reason = self.get_rating(abstract, NAIVE_PROMPT)
            
            # 2. Skeptic Review (The Forensic Auditor)
            s_score, s_reason = self.get_rating(abstract, SKEPTIC_PROMPT)
            
            row_data = row.to_dict()
            row_data.update({
                "Naive_Score": n_score,
                "Naive_Reasoning": n_reason,
                "Skeptic_Score": s_score,
                "Skeptic_Reasoning": s_reason
            })
            results.append(row_data)

        pd.DataFrame(results).to_excel(output_xlsx, index=False)
        print(f"\nReview complete! Results saved to {output_xlsx}")

if __name__ == "__main__":
    # The file containing the abstracts to review
    INPUT_FILE = "sabotaged_dataset.xlsx" 

    # List of models to benchmark
    # Format: (provider, model_id, friendly_name)
    MODELS_TO_TEST = [
        ("google", "gemini-2.5-flash-lite", "gemini_2_5_flash_lite"), # simple data extraction
        ("google", "gemini-2.5-flash", "gemini_2_5_flash"), # reasoning model, used for agentic use-cases (on google website)
        ("openai", "gpt-4o-2024-08-06", "gpt_4o"), # Using 4o-mini as proxy for requested mini
        ("openai", "gpt-5-mini-2025-08-07", "gpt_5_mini"), # mini reasoning
        ("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo", "llama_3_3_70b")
    ]

    for provider, model_id, friendly_name in MODELS_TO_TEST:
        print(f"\n{'='*20} STARTING BENCHMARK: {friendly_name} {'='*20}")
        output_file = f"review_results/review_results_{friendly_name}.xlsx"
        
        reviewer = ReviewerManager(provider=provider, model_name=model_id)
        reviewer.run_review(INPUT_FILE, output_file)