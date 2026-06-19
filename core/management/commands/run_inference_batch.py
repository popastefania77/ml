from django.core.management.base import BaseCommand
from django.db import transaction
from core.models import NewsArticle
from core.ml_service import FixMatchInferenceService
from tqdm import tqdm

class Command(BaseCommand):
    help = 'Evaluează articolele neprocesate din producție folosind rețeaua neuronală.'

    def handle(self, *args, **kwargs):
        unprocessed_articles = NewsArticle.objects.filter(final_label__isnull=True, is_test_set=False)
        
        total_unprocessed = unprocessed_articles.count()
        if total_unprocessed == 0:
            self.stdout.write(self.style.SUCCESS("Toate articolele au fost deja procesate!"))
            return

        self.stdout.write(f"⚙️ Începem inferența pentru {total_unprocessed} articole...")
        ml_service = FixMatchInferenceService()
        TAU_ACTIVE = 0.65 

        batch_size = 1000
        articles_to_update = []

        for article in tqdm(unprocessed_articles.iterator(), total=total_unprocessed):
            prediction = ml_service.predict(article.original_text)
            is_uncertain = prediction['confidence'] < TAU_ACTIVE
            
            article.predicted_label = prediction['predicted_label']
            article.confidence_score = prediction['confidence']
            article.needs_review = is_uncertain
            article.final_label = None if is_uncertain else prediction['predicted_label']
            
            articles_to_update.append(article)

            if len(articles_to_update) >= batch_size:
                NewsArticle.objects.bulk_update(
                    articles_to_update, 
                    ['predicted_label', 'confidence_score', 'needs_review', 'final_label']
                )
                articles_to_update = []

        if articles_to_update:
            NewsArticle.objects.bulk_update(
                articles_to_update, 
                ['predicted_label', 'confidence_score', 'needs_review', 'final_label']
            )

        self.stdout.write(self.style.SUCCESS("Inferență completă! Datele sunt gata pentru Active Learning."))