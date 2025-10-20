from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, PeftConfig
import uvicorn
import re
import os

app = FastAPI(title="IELTS Writing Evaluator API", version="1.0.0")

# Global variables
model = None
tokenizer = None
device = None

class IELTSEvaluationRequest(BaseModel):
    prompt: str = Field(..., description="The IELTS writing task/question")
    essay: str = Field(..., description="The student's essay to evaluate")
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.3

class IELTSEvaluationResponse(BaseModel):
    evaluation: str
    scores: Optional[dict] = None

def load_model_safe(model_path="./model"):
    global model, tokenizer, device
    
    print("=" * 60)
    print("Loading IELTS Evaluation Model...")
    print("=" * 60)

    # ✅ Phát hiện GPU
    if torch.cuda.is_available():
        device = "cuda"
        print(f"🔥 GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("⚠ No GPU found — using CPU (will be slow)")

    try:
        peft_config = PeftConfig.from_pretrained(model_path)
        base_model_name = peft_config.base_model_name_or_path
        
        print(f"Base model: {base_model_name}")

        # ✅ Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # ✅ Load model properly on GPU
        print("Loading base model with quantization...")

        if device == "cuda":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float32,
                device_map={"": device},
                trust_remote_code=True,
            )

        print("Loading LoRA adapter...")
        model = PeftModel.from_pretrained(base_model, model_path)

        # ✅ Ép về GPU nếu device_map không tự set
        model = model.to(device)
        model.eval()

        print(f"✅ Model loaded on {device} | dtype={model.dtype}")
        return True

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise e

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    load_model_safe()

@app.get("/")
async def root():
    return {
        "message": "IELTS Writing Evaluator API",
        "status": "healthy",
        "device": device,
        "endpoints": {
            "evaluate": "POST /evaluate - Evaluate IELTS writing",
            "health": "GET /health - Health check"
        }
    }

@app.get("/health")
async def health_check():
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": device,
        "dtype": str(model.dtype)
    }

def extract_scores(response: str) -> dict:
    """Extract IELTS band scores from response"""
    scores = {}
    
    patterns = {
        "task_achievement": r"Task\s+Achievement[:\s]+(\d+(?:\.\d+)?)",
        "coherence_cohesion": r"Coherence\s+(?:and|&)\s+Cohesion[:\s]+(\d+(?:\.\d+)?)",
        "lexical_resource": r"Lexical\s+Resource[:\s]+(\d+(?:\.\d+)?)",
        "grammatical_range": r"Grammatical\s+Range\s+(?:and|&)\s+Accuracy[:\s]+(\d+(?:\.\d+)?)",
        "overall_band": r"Overall\s+(?:Band\s+)?Score[:\s]+(\d+(?:\.\d+)?)"
    }
    
    for key, pattern in patterns.items():
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            try:
                scores[key] = float(match.group(1))
            except:
                pass
    
    return scores if scores else None

@app.post("/evaluate", response_model=IELTSEvaluationResponse)
async def evaluate_ielts_writing(request: IELTSEvaluationRequest):
    """Evaluate IELTS writing essay"""
    
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503, 
            detail="Model not loaded yet. Please wait for startup to complete."
        )
    
    try:
        # Format input
        evaluation_prompt = f"""<s>[INST] You are an IELTS examiner. Evaluate the following essay.

Writing Task:
{request.prompt}

Essay:
{request.essay}

Provide:
- Task Achievement: [score]
- Coherence and Cohesion: [score]
- Lexical Resource: [score]
- Grammatical Range and Accuracy: [score]
- Overall Band Score: [score]
- Detailed feedback
[/INST]"""
        
        # Tokenize
        inputs = tokenizer(
            evaluation_prompt, 
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(device)
        
        # Generate
        print(f"Generating (max_tokens={request.max_tokens}, temp={request.temperature})...")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=0.9,
                do_sample=True if request.temperature > 0 else False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        # Decode only generated part
        generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
        evaluation = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        
        print(f"✓ Generated {len(evaluation)} characters")
        
        # Extract scores
        scores = extract_scores(evaluation)
        
        return IELTSEvaluationResponse(
            evaluation=evaluation,
            scores=scores
        )
        
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("IELTS Writing Evaluator API")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)