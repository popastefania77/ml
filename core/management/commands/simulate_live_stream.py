import time
from django.core.management.base import BaseCommand
from datasets import load_dataset
from core.models import process_and_route_article 

class Command(BaseCommand):
    help = 'Simulează fluxul de date apelând process_and_route_article pentru fiecare instanță.'

    def add_arguments(self, parser):
        parser.add_argument('--count', type=int, default=1000, help='Numărul de articole de simulat.')
        parser.add_argument('--delay', type=float, default=1.5, help='Latența simulată în secunde.')

    def handle(self, *args, **kwargs):
        count = kwargs['count']
        delay = kwargs['delay']

        self.stdout.write("Ne conectăm la fluxul de date AG News...")
        dataset = load_dataset("SetFit/ag_news")
        label_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

        START_INDEX = 52200
        END_INDEX = START_INDEX + count

        try:
            stream_data = dataset['train'].select(range(START_INDEX, END_INDEX))
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Eroare la partiționarea datelor: {e}"))
            return

        self.stdout.write(self.style.SUCCESS(f"Începem ingestia live a {count} articole..."))

        try:
            for i, item in enumerate(stream_data):
                raw_text = item['text']
                real_label = label_map[item['label']]

                article = process_and_route_article(raw_text=raw_text, real_label=real_label)

                score_formatat = f"{article.confidence_score:.2f}"
                if article.needs_review:
                    status = self.style.WARNING(f"Direcționat spre interfață (Confidență: {score_formatat})")
                else:
                    status = self.style.SUCCESS(f"Automat: {article.final_label} (Confidență: {score_formatat})")
                
                self.stdout.write(f"[{i+1}/{count}] {status} | ID DB: {article.id}")

                time.sleep(delay)

        except KeyboardInterrupt:
            self.stdout.write(self.style.WARNING("Flux întrerupt manual de către utilizator."))

        self.stdout.write(self.style.SUCCESS("Sesiunea de simulare a fluxului s-a încheiat!"))