from django.core.management.base import BaseCommand
from core.models import NewsArticle
from core.ml_service import FixMatchInferenceService
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

class Command(BaseCommand):
    help = 'Evaluează performanța modelului CURENT pe setul de date izolat (Găleata B).'

    def handle(self, *args, **kwargs):
        test_articles = NewsArticle.objects.filter(
            real_label__isnull=False, 
            is_test_set=True
        )

        if not test_articles.exists():
            self.stdout.write(self.style.WARNING("Nu există date de test în sistem."))
            return

        self.stdout.write(f"Începem examinarea a {test_articles.count()} articole de test...")

        ml_service = FixMatchInferenceService()

        y_true = []
        y_pred = []

        for article in test_articles:
            y_true.append(article.real_label)
            
            prediction = ml_service.predict(article.original_text)
            y_pred.append(prediction['predicted_label'])

        target_names = ["World", "Sports", "Business", "Sci/Tech"]

        self.stdout.write("\n" + "="*15 + " RAPORT DE CLASIFICARE " + "="*15)
        print(classification_report(y_true, y_pred, target_names=target_names))

        self.stdout.write("\n" + "="*15 + " MATRICEA DE CONFUZIE " + "="*15)
        cm = confusion_matrix(y_true, y_pred, labels=target_names)
        df_cm = pd.DataFrame(cm, index=target_names, columns=target_names)
        print(df_cm)