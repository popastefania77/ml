from django.shortcuts import render
from django.http import HttpResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.http import require_POST
from .models import NewsArticle, TrainingLog
from .tasks import trigger_dynamic_finetuning
from django.core.cache import cache


def dashboard_view(request):
    uncertain_articles = NewsArticle.objects.filter(needs_review=True, reviewed_by_human=False)
    initial_pending_count = NewsArticle.objects.filter(
        needs_review=True, 
        reviewed_by_human=False,
        final_label__isnull=True
    ).count()
    
    return render(request, 'dashboard.html', {
        'uncertain_articles': uncertain_articles,
        'initial_pending_count':initial_pending_count
    })


@require_POST
def submit_human_correction(request, article_id: int, selected_label: str):
    article = get_object_or_404(NewsArticle, id=article_id)
    
    article.final_label = selected_label
    article.reviewed_by_human = True
    article.needs_review = False
    article.save()
    
    new_data = NewsArticle.objects.filter(
        reviewed_by_human=True, 
        used_in_training=False
    )[:10]
    
    if new_data.count() >= 10:
        is_training = cache.get('is_training', False)
        
        if not is_training:
            # 2. Punem lacătul (timeout 1 oră pentru a preveni blocajele definitive)
            cache.set('is_training', True, timeout=3600)
            
            # 3. Eager Reset: Extragem ID-urile și le marcăm instantaneu ca folosite
            article_ids = list(new_data.values_list('id', flat=True))
            NewsArticle.objects.filter(id__in=article_ids).update(used_in_training=True)
        
        trigger_dynamic_finetuning.delay(article_ids)

    return HttpResponse("")

def partial_news_list(request):
    active_ids_str_list = request.GET.getlist('active_ids')
    active_ids = [int(x) for x in active_ids_str_list if x.isdigit()]

    last_id = max(active_ids) if active_ids else 0


    uncertain_articles = NewsArticle.objects.filter(
        needs_review=True, 
        reviewed_by_human=False,
        id__gt=last_id
    ).order_by('id')

    resolved_ids_to_remove = []
    if active_ids:
        # Interogăm baza de date pentru a vedea care din aceste ID-uri au primit o etichetă (final_label)
        resolved_articles = NewsArticle.objects.filter(
            id__in=active_ids, 
            final_label__isnull=False
        ).values_list('id', flat=True)
        
        resolved_ids_to_remove = list(resolved_articles)

    pending_count = NewsArticle.objects.filter(
        needs_review=True, 
        reviewed_by_human=False,
        final_label__isnull=True
    ).count()
    
    
    return render(request, '_news_list.html', {
        'uncertain_articles': uncertain_articles,
        'resolved_ids': resolved_ids_to_remove,
        'pending_count': pending_count
    })
