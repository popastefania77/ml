from django.db import models, transaction
from .ml_service import FixMatchInferenceService

class NewsArticle(models.Model):
    original_text = models.TextField(verbose_name="Text Brut Știre")
    
    predicted_label = models.CharField(max_length=50, null=True, blank=True, verbose_name="Predicția Inițială")
    confidence_score = models.FloatField(null=True, blank=True, verbose_name="Scor Confidență (Softmax)")
    
    needs_review = models.BooleanField(
        default=False, 
        verbose_name="Necesită Revizuire Umană"
    )
    final_label = models.CharField(
        max_length=50, 
        null=True, 
        blank=True, 
        verbose_name="Eticheta Finală"
    )
    reviewed_by_human = models.BooleanField(
        default=False, 
        verbose_name="Validat de Om"
    )
    used_in_training = models.BooleanField(default=False)
    real_label = models.CharField(
        max_length=50, 
        null=True, 
        blank=True, 
        verbose_name="Eticheta Reală"
    )
    is_test_set = models.BooleanField(
        default=False, 
        verbose_name="Rezervat pentru Setul de Testare"
    )
    
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        status = "Incert" if self.needs_review else f"{self.final_label}"
        return f"[{status}] {self.original_text[:50]}..."

    class Meta:
        verbose_name = "Știre"
        verbose_name_plural = "Știri"
        ordering = ['-created_at']

def process_and_route_article(raw_text: str, real_label: str = None) -> NewsArticle:
    ml_service = FixMatchInferenceService()
    prediction = ml_service.predict(raw_text)
    
    TAU_ACTIVE = 0.65
    is_uncertain = prediction['confidence'] < TAU_ACTIVE
    
    with transaction.atomic():
        article = NewsArticle.objects.create(
            original_text=raw_text,
            real_label=real_label,
            predicted_label=prediction['predicted_label'],
            confidence_score=prediction['confidence'],
            needs_review=is_uncertain,
            final_label=None if is_uncertain else prediction['predicted_label']
        )
    return article


def predict_and_update_article(article_instance: NewsArticle) -> NewsArticle:
    ml_service = FixMatchInferenceService()
    prediction = ml_service.predict(article_instance.original_text)
    
    TAU_ACTIVE = 0.65
    is_uncertain = prediction['confidence'] < TAU_ACTIVE
    
    article_instance.predicted_label = prediction['predicted_label']
    article_instance.confidence_score = prediction['confidence']
    article_instance.needs_review = is_uncertain
    
    if not is_uncertain:
        article_instance.final_label = prediction['predicted_label']
        
    article_instance.save(update_fields=[
        'predicted_label', 
        'confidence_score', 
        'needs_review', 
        'final_label'
    ])
    
    return article_instance