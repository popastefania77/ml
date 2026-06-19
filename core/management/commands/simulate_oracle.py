import threading
from django.core.management.base import BaseCommand
from core.models import NewsArticle
from core.tasks import run_finetuning_process

class Command(BaseCommand):
    help = 'Simulează expertul uman etichetând automat datele incerte și declanșând reantrenarea.'

    def add_arguments(self, parser):
        parser.add_argument('--count', type=int, default=50, help='Numărul de instanțe de etichetat')

    def handle(self, *args, **options):
        limit = options['count']
        
        uncertain_articles = NewsArticle.objects.filter(
            needs_review=True,
            reviewed_by_human=False,
            is_test_set=False,
            real_label__isnull=False
        )[:limit]

        if not uncertain_articles.exists():
            self.stdout.write(self.style.WARNING("Nu există articole incerte de etichetat în producție."))
            return

        count = 0
        self.stdout.write(f"Resursa umană a început etichetarea a {len(uncertain_articles)} articole...")

        for article in uncertain_articles:
            article.final_label = article.real_label
            article.reviewed_by_human = True
            article.needs_review = False
            article.save()
            count += 1

        self.stdout.write(self.style.SUCCESS(f"S-au etichetat automat {count} articole."))

        # self.stdout.write("Declanșăm procesul de reantrenare a rețelei DistilBERT...")
        
        # try:
        #     run_finetuning_process()
        #     self.stdout.write(self.style.SUCCESS("Simulare completă! Modelul a generat un nou Checkpoint."))
        # except Exception as e:
        #     self.stdout.write(self.style.ERROR(f"Eroare la antrenament: {str(e)}"))