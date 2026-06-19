import os
from django.core.management.base import BaseCommand
from datasets import load_dataset
from core.models import NewsArticle
from tqdm import tqdm

class Command(BaseCommand):
    help = 'Descarcă setul de date AG News și îl încarcă brut în PostgreSQL.'

    def handle(self, *args, **kwargs):
        self.stdout.write("Curățăm baza de date...")
        NewsArticle.objects.all().delete()

        self.stdout.write("Descărcăm AG News de pe HuggingFace...")
        dataset = load_dataset("SetFit/ag_news")
        label_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

        articles_to_create = []


        test_data = dataset['test']
        self.stdout.write(f"Pregătim {len(test_data)} articole pentru seiful de Test...")
        
        for item in test_data:
            articles_to_create.append(
                NewsArticle(
                    original_text=item['text'],
                    real_label=label_map[item['label']],
                    is_test_set=True,
                    needs_review=False
                )
            )

        LIMIT_PROD = 50000
        OFFSET = 1200
        train_data = dataset['train'].select(range(OFFSET, OFFSET + LIMIT_PROD))
        self.stdout.write(f"Pregătim fluxul brut de producție ({LIMIT_PROD} articole)...")
        
        for item in train_data:
            articles_to_create.append(
                NewsArticle(
                    original_text=item['text'],
                    real_label=label_map[item['label']],
                    is_test_set=False,
                    needs_review=False
                )
            )

        self.stdout.write("💾 Salvăm datele în PostgreSQL (Bulk Insert)...")
        NewsArticle.objects.bulk_create(articles_to_create, batch_size=5000)
        
        self.stdout.write(self.style.SUCCESS(f"Ingestie completă! Total: {len(articles_to_create)} articole stocate."))