import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import os

class FixMatchInferenceService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(FixMatchInferenceService, cls).__new__(cls)
            cls._instance._initialize_model()
        return cls._instance

    def _initialize_model(self):
        self.device = torch.device('cpu')

        models_dir = './models'
        base_prefix = 'saved_fixmatch_agnews'
        
        valid_models = []
        if os.path.exists(models_dir):
            for folder in os.listdir(models_dir):
                if folder.startswith(base_prefix):
                    valid_models.append(folder)
        
        if valid_models:
            valid_models.sort(reverse=True)
            latest_version = valid_models[0]
            model_path_to_load = os.path.join(models_dir, latest_version)
            
            if "_v_" in latest_version:
                print(f"[SISTEM] Se încarcă modelul RECALIBRAT din: {latest_version}")
            else:
                print(f"[SISTEM] Se încarcă modelul STATIC din: {latest_version}")
        else:
            print("[AVERTISMENT] Nu s-a găsit modelul local. Se descarcă modelul brut.")
            model_path_to_load = 'distilbert-base-uncased'

        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_path_to_load)
        
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_path_to_load, 
            num_labels=4
        ).to(self.device)
        
        self.model.eval()

    def predict(self, text: str) -> dict:
        encodings = self.tokenizer(
            text, 
            truncation=True, 
            padding=True, 
            max_length=128, 
            return_tensors='pt'
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encodings)
            probabilities = F.softmax(outputs.logits, dim=-1)[0]
            confidence_score, predicted_idx = torch.max(probabilities, dim=0)

        class_names = ["World", "Sports", "Business", "Sci/Tech"]
        
        return {
            "predicted_label": class_names[predicted_idx.item()],
            "confidence": confidence_score.item()
        }
    
    def reload_model_weights(self):
        print("[SISTEM ML] Se solicită reîncărcarea ponderilor în RAM...")
        
        if hasattr(self, 'model'):
            del self.model
            del self.tokenizer
            import gc
            gc.collect()
        
        self._initialize_model()