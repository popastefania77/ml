import threading
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from .models import NewsArticle, predict_and_update_article
from .ml_service import FixMatchInferenceService
import datetime
from django.core.cache import cache
from sklearn.metrics import classification_report, accuracy_score
import random

def run_finetuning_process(article_ids):
    try:
        print("[ACTIVE LEARNING] Pornim recalibrarea rețelei...")
        
        new_data = NewsArticle.objects.filter(id__in=article_ids)
        if not new_data.exists():
            return

        label_map = {"World": 0, "Sports": 1, "Business": 2, "Sci/Tech": 3}
        texts = [article.original_text for article in new_data]
        labels = [label_map[article.final_label] for article in new_data]

        ml_service = FixMatchInferenceService()
        tokenizer = ml_service.tokenizer
        model = ml_service.model
        device = ml_service.device

        model.train()
        
        encodings = tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors='pt')
        labels_tensor = torch.tensor(labels)
        dataset = TensorDataset(encodings['input_ids'], encodings['attention_mask'], labels_tensor)
        dataloader = DataLoader(dataset, batch_size=5, shuffle=True)

        optimizer = AdamW(model.parameters(), lr=1e-5)

        for batch in dataloader:
            optimizer.zero_grad()
            input_ids = batch[0].to(device)
            attention_mask = batch[1].to(device)
            target_labels = batch[2].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=target_labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

        model.eval()

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = f'./models/saved_fixmatch_agnews_v_{timestamp}'
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        print(f"[SISTEM] Versiune nouă a modelului salvată în {save_path}")

        # for article in new_data:
        #     article.used_in_training = True
        #     article.save()

        print(f"[ACTIVE LEARNING] Succes! Model recalibrat pe {len(texts)} instanțe noi.")

        rescore_pool_backlog()


    except Exception as e:
        print(f"[EROARE CRITICĂ] Recalibrarea a eșuat: {e}")
            
    finally:
        try:
            unprocessed_qs = NewsArticle.objects.filter(
                reviewed_by_human=True, 
                used_in_training=False
            )
            
            if unprocessed_qs.count() >= 10:
                print("[ACTIVE LEARNING] S-au detectat instanțe noi în așteptare. Declanșăm calibrarea în cascadă...")
                
                next_article_ids = list(unprocessed_qs.values_list('id', flat=True)[:10])
                NewsArticle.objects.filter(id__in=next_article_ids).update(used_in_training=True)
                
                cache.set('is_training', True, timeout=3600)
                
                trigger_dynamic_finetuning.delay(next_article_ids)

            else:
                cache.delete('is_training')
                print("[SISTEM] Training terminat. Gata pentru o nouă iterație.")
        except Exception as db_error:
            cache.delete('is_training')
            print(f"[EROARE CRITICĂ] Eșec la verificarea loturilor noi. Training terminat: {db_error}")

def trigger_dynamic_finetuning(article_ids):
    thread = threading.Thread(target=run_finetuning_process, args=(article_ids,))
    thread.start()


trigger_dynamic_finetuning.delay = trigger_dynamic_finetuning


def rescore_pool_backlog():
    print("[RE-EVALUARE] Se încarcă noul model în memorie...")
    
    ml_service = FixMatchInferenceService()
    ml_service.reload_model_weights()
    
    backlog_incert = NewsArticle.objects.filter(
        is_test_set=False,
        final_label__isnull=True
    )
    
    total_backlog = backlog_incert.count()
    
    if total_backlog > 0:
        print(f"[RE-EVALUARE] Rescanăm {total_backlog} instanțe istorice incerte...")
        rezolvate_automat = 0
        
        for article in backlog_incert:
            predict_and_update_article(article)
            
            if article.final_label is not None:
                rezolvate_automat += 1
                
        print(f"[ML] Noul model a rezolvat autonom {rezolvate_automat} din cele {total_backlog} articole incerte!")
    else:
        print("[BACKLOG GOL] Nu există articole incerte de re-evaluat.")
