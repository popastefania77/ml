from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard_view, name='dashboard'),
    path('review/<int:article_id>/<path:selected_label>/', views.submit_human_correction, name='submit_human_correction'),
    path('partial/news-list/', views.partial_news_list, name='partial_news_list'),
]