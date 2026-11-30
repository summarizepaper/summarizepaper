import collections
import csv
import datetime

import requests
from django import forms
from django.conf import settings
from django.contrib import admin, messages
from django.contrib.auth.admin import GroupAdmin as BaseGroupAdmin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from django.contrib.auth.models import Group, User
from django.core.exceptions import PermissionDenied
from django.http import HttpResponse
from django.db import models
from django.db.models import Count, Exists, IntegerField, OuterRef, Prefetch, Q, Subquery
from django.db.models.functions import Coalesce
from django.shortcuts import redirect, render
from django.urls import path, reverse
from django.utils import timezone
from django.utils.html import format_html
from django.views.decorators.http import require_POST
from unfold.admin import ModelAdmin, StackedInline
from unfold.forms import AdminPasswordChangeForm, UserChangeForm, UserCreationForm
from unfold.widgets import UnfoldAdminTextareaWidget

from . import activity, guides, letters, usage
from .models import (AIPrice, AIUsage, AIassistant, AnnouncedPaper, ArxivBatch, ArxivPaper, Author, CategorySynthesis, DigestClick,
                     DigestEdition, DigestFeedback,
                     DigestItem, DigestSubscription, Generated, Guide, ToolExample, NeighbourFeedback, PaperAuthor, PaperHistory,
                     PaperScore, PaymentPlan, PDFHistory, PickledData, PressKitReport, Search, SiteSettings, SummaryPaper,
                     SuppressedEmail, EmailEvent, OutreachContact, TdmCount, TdmDecision, UserPlan, PremiumGrant, RemovedPaper, Vote)

admin.site.index_title = 'Administration'


def dashboard_callback(request, context):
    """Numbers shown on the admin home page (UNFOLD["DASHBOARD_CALLBACK"])."""
    now = timezone.now()
    day, week = now - timezone.timedelta(days=1), now - timezone.timedelta(days=7)
    premium = User.objects.annotate(**_premium_annotations()).filter(_premium_q()).count()
    cfg = SiteSettings.current()
    context['kpis'] = [
        ('Utilisateurs', User.objects.count(), '+%d cette semaine' % User.objects.filter(date_joined__gte=week).count(),
         reverse('admin:auth_user_changelist')),
        ('Premium', premium, 'abonnements ou accès complets offerts', reverse('admin:auth_user_changelist') + '?premium=yes'),
        ('Résumés (24 h)', PaperHistory.objects.filter(created__gte=day).count(),
         '%d sur 7 jours' % PaperHistory.objects.filter(created__gte=week).count(),
         reverse('admin:summarizer_paperhistory_changelist')),
        ('Questions (24 h)', AIassistant.objects.filter(created__gte=day).count(),
         '%d sur 7 jours' % AIassistant.objects.filter(created__gte=week).count(),
         reverse('admin:summarizer_aiassistant_changelist')),
    ]
    week_cost = usage.summary(7)
    context['kpis'].append(('Coût IA (7 j)', '$%.2f' % week_cost['total'],
                            'modèles sans prix : %s' % ', '.join(week_cost['unpriced']) if week_cost['unpriced']
                            else 'Ventilation par outil et modèle · estimation USD', reverse('admin:summarizer_aiusage_changelist') + '?periode=7'))
    context['site_settings'] = cfg
    context['recent_users'] = User.objects.order_by('-date_joined')[:8]
    return context


def activity_view(request):
    """/admin/activite/: what happened on a given day (activity.py). The whole day is sent at once and the page
    filters it in the browser (admin-activity.js); the reliability of the assistant and the letters, slower to
    count, come after (?partie=fiabilite)."""
    try:
        day = datetime.date.fromisoformat(request.GET.get('jour', ''))
    except ValueError:
        day = activity.today()
    staff = request.GET.get('equipe') == '1'
    if request.GET.get('partie') == 'fiabilite':
        return render(request, 'admin/summarizer/activity_reliability.html',
                      {'day': day, 'quality': activity.answer_quality(day), 'letters': letters.review()})
    events = activity.feed(day, staff=staff)
    per_kind = collections.Counter(e['kind'] for e in events)
    feed = [{'t': e['time'].strftime('%H:%M'), 'k': e['kind'], 'x': e['text'][:300], 'd': e['detail'], 'h': e['href'],
             'w': e['who'], 'wu': e['who_url'], 'p': e['person'], 'a': e['alert'], 'n': e['anonymous']} for e in events]
    kinds = [(k, label) for k, (label, _) in activity.KINDS.items()]
    context = dict(admin.site.each_context(request), title='Activité du %s' % day.strftime('%d/%m/%Y'),
                   day=day, previous=day - datetime.timedelta(days=1),
                   next=day + datetime.timedelta(days=1) if day < activity.today() else None,
                   is_today=day == activity.today(), staff=staff, kinds=kinds, per_kind=dict(per_kind),
                   numbers=activity.numbers(day, staff), feed=feed, watch=activity.watch(),
                   feed_kinds={k: {'label': label, 'icon': icon} for k, (label, icon) in activity.KINDS.items()},
                   truncated=[activity.KINDS[k][0] for k, n in per_kind.items()
                              if n >= (activity.VISIT_LIMIT if k == 'visit' else activity.FEED_LIMIT)],
                   tools=activity.tools(day, staff), sources=activity.sources(day, staff))
    return render(request, 'admin/summarizer/activity.html', context)


def conversions_view(request):
    """/admin/conversions/: from a visit to a paid subscription over 7, 30 or 60 days (conversions.py)."""
    from . import conversions
    try:
        days = int(request.GET.get('jours', 30))
    except ValueError:
        days = 30
    days = days if days in conversions.PERIODS else 30
    context = dict(admin.site.each_context(request), title='Conversions', periods=conversions.PERIODS,
                   report=conversions.report(days))
    return render(request, 'admin/summarizer/conversions.html', context)


# --- site settings: quotas and AI models ---------------------------------

def _check_model(name):
    """Error message when OpenAI does not know this model, None when it does or cannot be asked."""
    key = getattr(settings, 'OPENAI_KEY', None)
    if not key:
        return None
    try:
        response = requests.get('https://api.openai.com/v1/models/' + name,
                                headers={'Authorization': 'Bearer %s' % key}, timeout=10)
    except requests.RequestException:
        return None
    if response.status_code == 404:
        return 'OpenAI ne connaît pas le modèle « %s » avec notre clé API.' % name
    return None


class SiteSettingsForm(forms.ModelForm):
    class Meta:
        model = SiteSettings
        fields = '__all__'

    def clean(self):
        data = super().clean()
        for field in ('model_free', 'model_paid', 'model_tts'):
            name = (data.get(field) or '').strip()
            data[field] = name
            if name and field in self.changed_data:
                error = _check_model(name)
                if error:
                    self.add_error(field, error)
        return data


@admin.register(SiteSettings)
class SiteSettingsAdmin(ModelAdmin):
    form = SiteSettingsForm
    readonly_fields = ('last_change',)
    fieldsets = (
        ('Résumés', {'fields': ('anonymous_runs_per_day', 'free_runs_per_day', 'anonymous_readings_per_day', 'free_readings_per_day'),
                      'description': 'Sans compte : par adresse IP. Avec un compte gratuit : par compte. Gardez le compte gratuit au-dessus, c’est ce qui pousse à en créer un.'}),
        ('Questions à l’assistant', {'fields': ('chat_anonymous_per_day', 'chat_user_per_day', 'chat_paid_per_day')}),
        ('Modèles IA', {'fields': ('model_free', 'model_paid', 'model_tts', 'tts_voice'),
                        'description': 'Les changements s’appliquent en moins de 30 secondes sur tous les serveurs.'}),
        (None, {'fields': ('last_change',)}),
    )

    @admin.display(description='dernière modification')
    def last_change(self, cfg):
        return cfg.updated

    def has_add_permission(self, request):
        return False

    def has_delete_permission(self, request, obj=None):
        return False

    def changelist_view(self, request, extra_context=None):
        # a single row: go straight to its form
        return redirect(reverse('admin:summarizer_sitesettings_change', args=[SiteSettings.current().pk]))


# --- users ----------------------------------------------------------------

def _count_per_user(model):
    rows = model.objects.filter(user=OuterRef('pk')).order_by().values('user').annotate(n=Count('pk')).values('n')
    return Coalesce(Subquery(rows, output_field=IntegerField()), 0)


def _current_grants():
    return PremiumGrant.objects.filter(active=True, user__is_active=True).filter(Q(expires__isnull=True) | Q(expires__gte=timezone.now()))


def _premium_annotations():
    plan = UserPlan.objects.filter(user=OuterRef('pk')).order_by('-created', '-pk')
    return {'plan_paid': Subquery(plan.values('paid')[:1]),
            'plan_expires': Subquery(plan.values('expires')[:1]),
            'gift_premium': Exists(_current_grants().filter(user=OuterRef('pk'), tool__in=('all', 'plus')))}


def _premium_q():
    return Q(is_active=True) & (Q(gift_premium=True) | (Q(plan_paid=True) & (Q(plan_expires__isnull=True) | Q(plan_expires__gte=timezone.now()))))


class PremiumFilter(admin.SimpleListFilter):
    title = 'Premium'
    parameter_name = 'premium'

    def lookups(self, request, model_admin):
        return (('yes', 'Oui'), ('no', 'Non'))

    def queryset(self, request, queryset):
        if self.value() == 'yes':
            return queryset.filter(_premium_q())
        if self.value() == 'no':
            return queryset.exclude(_premium_q())
        return queryset


class UserPlanInline(StackedInline):
    model = UserPlan
    extra = 0
    fields = ('payment_plan', 'paid', 'tier', 'expires', 'canceling', 'stripe_customer_id', 'stripe_subscription_id', 'created')
    readonly_fields = ('created',)
    verbose_name = 'abonnement'
    verbose_name_plural = 'abonnements (le plus récent compte ; sans date de fin = Premium offert à vie)'


class PremiumGrantForm(forms.ModelForm):
    class Meta:
        model = PremiumGrant
        fields = '__all__'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from .premium_tools import TOOL_CHOICES
        # A newly added inline must not silently default to full Premium.
        self.fields['tool'].choices = [('', 'Choisissez un accès')] + list(TOOL_CHOICES)


class PremiumGrantInline(StackedInline):
    model = PremiumGrant
    form = PremiumGrantForm
    fk_name = 'user'
    extra = 0
    fields = ('tool', 'active', 'expires', 'note', 'granted_by', 'created')
    readonly_fields = ('granted_by', 'created')
    verbose_name = 'accès Premium offert'
    verbose_name_plural = 'accès offerts : Premium complet ou outil au choix (indépendants de Stripe)'


class GrantedToolFilter(admin.SimpleListFilter):
    title = 'Accès offert'
    parameter_name = 'granted_tool'

    def lookups(self, request, model_admin):
        from .premium_tools import TOOL_CHOICES
        return TOOL_CHOICES

    def queryset(self, request, queryset):
        from .premium_tools import TOOL_KEYS
        if self.value() in TOOL_KEYS:
            return queryset.filter(pk__in=_current_grants().filter(tool=self.value()).values('user_id'))
        return queryset


class DigestInline(StackedInline):
    model = DigestSubscription
    extra = 0
    fields = ('name', 'categories', 'keywords', 'profile', 'reference_papers', 'authors', 'lang', 'level', 'volume',
              'bundle_alerts', 'frequency', 'weekday', 'send_hour', 'timezone', 'active', 'last_sent')
    readonly_fields = ('last_sent',)


admin.site.unregister(User)
admin.site.unregister(Group)


@admin.register(Group)
class GroupAdmin(BaseGroupAdmin, ModelAdmin):
    pass


@admin.register(User)
class SiteUserAdmin(BaseUserAdmin, ModelAdmin):
    form = UserChangeForm
    add_form = UserCreationForm
    change_password_form = AdminPasswordChangeForm
    list_display = ('username', 'email', 'date_joined', 'last_login', 'is_active', 'premium', 'offered_tools', 'summaries', 'questions')
    list_filter = (PremiumFilter, GrantedToolFilter, 'is_active', 'is_staff', 'date_joined')
    search_fields = ('username', 'email', 'first_name', 'last_name')
    ordering = ('-date_joined',)
    inlines = (PremiumGrantInline, UserPlanInline, DigestInline)

    def get_queryset(self, request):
        return super().get_queryset(request).annotate(
            **_premium_annotations(), n_summaries=_count_per_user(PaperHistory),
            n_questions=_count_per_user(AIassistant),
        ).prefetch_related(Prefetch('premium_grants', queryset=_current_grants(), to_attr='current_grants'))

    @admin.display(boolean=True, description='Premium complet')
    def premium(self, user):
        return user.is_active and (bool(user.gift_premium) or (bool(user.plan_paid) and
                (user.plan_expires is None or user.plan_expires >= timezone.now())))

    @admin.display(description='Accès offerts')
    def offered_tools(self, user):
        return ', '.join(str(g.get_tool_display()) for g in user.current_grants) or '—'

    def save_formset(self, request, form, formset, change):
        if formset.model is PremiumGrant:
            instances = formset.save(commit=False)
            for obj in formset.deleted_objects:
                obj.delete()
            for obj in instances:
                if not obj.pk:
                    obj.granted_by = request.user
                obj.save()
            formset.save_m2m()
        else:
            super().save_formset(request, form, formset, change)

    @admin.display(description='résumés', ordering='n_summaries')
    def summaries(self, user):
        return user.n_summaries

    @admin.display(description='questions', ordering='n_questions')
    def questions(self, user):
        return user.n_questions


# --- blog articles --------------------------------------------------------

class GuideForm(forms.ModelForm):
    class Meta:
        model = Guide
        fields = '__all__'
        widgets = {
            'body': UnfoldAdminTextareaWidget(attrs={'rows': 40, 'style': 'font-family: ui-monospace, monospace'}),
            'extra': UnfoldAdminTextareaWidget(attrs={'rows': 10, 'style': 'font-family: ui-monospace, monospace'}),
        }


@admin.register(Guide)
class GuideAdmin(ModelAdmin):
    form = GuideForm
    list_after_template = 'admin/summarizer/guide/repository_guides.html'
    list_display = ('title', 'lang', 'slug', 'date', 'updated', 'draft', 'view_link')
    list_filter = ('lang', 'draft')
    search_fields = ('title', 'slug', 'description', 'body')
    prepopulated_fields = {'slug': ('title',)}
    actions = ('publish', 'unpublish')
    fieldsets = (
        (None, {'fields': ('lang', 'title', 'slug', 'description', 'draft', 'date', 'updated')}),
        ('Contenu', {'fields': ('body',)}),
        ('Avancé', {'classes': ('collapse',), 'fields': ('product', 'extra')}),
    )

    @admin.display(description='lien')
    def view_link(self, guide):
        return format_html('<a href="/{}/guides/{}/" target="_blank">voir</a>', guide.lang, guide.slug)

    def get_urls(self):
        view = self.admin_site.admin_view(require_POST(self.import_view))
        return [path('import/<str:lang>/<slug:slug>/', view, name='summarizer_guide_import')] + super().get_urls()

    def import_view(self, request, lang, slug):
        if (lang, slug) not in guides.repository_guides():
            messages.error(request, 'Aucun fichier content/guides/%s/%s.md.' % (lang, slug))
            return redirect('admin:summarizer_guide_changelist')
        guide = guides.import_file(lang, slug)
        messages.success(request, '« %s » est maintenant géré ici : le fichier du dépôt est ignoré pour cet article.'
                         % guide.title)
        return redirect('admin:summarizer_guide_change', guide.pk)

    def changelist_view(self, request, extra_context=None):
        in_db = set(Guide.objects.values_list('lang', 'slug'))
        repo = []
        for lang, slug in guides.repository_guides():
            if (lang, slug) not in in_db:
                guide = guides.load(lang, slug)
                if guide:
                    repo.append(guide)
        extra_context = dict(extra_context or {}, repository_guides=repo)
        return super().changelist_view(request, extra_context)

    @admin.action(description='Publier les articles sélectionnés')
    def publish(self, request, queryset):
        queryset.update(draft=False)

    @admin.action(description='Repasser en brouillon')
    def unpublish(self, request, queryset):
        queryset.update(draft=True)


# --- everything else ------------------------------------------------------

class RemovedPaperForm(forms.ModelForm):
    class Meta:
        model = RemovedPaper
        fields = ('arxiv_id', 'requested_by', 'contact', 'reason')

    def clean_arxiv_id(self):
        from . import takedown
        aid = takedown.base(self.cleaned_data['arxiv_id'])
        if not takedown._ID.fullmatch(aid):
            raise forms.ValidationError('Identifiant arXiv attendu, par exemple 2311.18453 ou hep-th/9901001.')
        if RemovedPaper.objects.filter(arxiv_id=aid).exclude(pk=self.instance.pk).exists():
            raise forms.ValidationError('Cet article est déjà retiré.')
        return aid


@admin.register(RemovedPaper)
class RemovedPaperAdmin(ModelAdmin):
    """An author asks for a paper to come off the site: saving it here answers 410 at every address naming it,
    leaves it out of every list and tool, and deletes what the site kept of it (takedown.py)."""
    form = RemovedPaperForm
    list_display = ('arxiv_id', 'requested_by', 'contact', 'created')
    search_fields = ('arxiv_id', 'requested_by', 'contact')
    readonly_fields = ('created', 'purged')
    fieldsets = ((None, {'fields': ('arxiv_id', 'requested_by', 'contact', 'reason', 'created', 'purged'),
                         'description': 'Enregistrer retire l’article du site (410 à toutes ses adresses, absent des '
                                        'listes et des outils) et supprime ce que le site en gardait : résumés, '
                                        'texte, index, résultats partagés. Ce que les membres en ont gardé pour '
                                        'eux (historique, collections, conversations) reste à eux. Supprimer la '
                                        'ligne remet l’article en ligne ; ses résumés seront refaits à la visite.'}),)

    def save_model(self, request, obj, form, change):
        from . import takedown
        super().save_model(request, obj, form, change)
        takedown.forget()
        counts, mentions = takedown.purge([obj.arxiv_id])
        done = ', '.join('%s %d' % (name, n) for name, n in counts if n) or 'rien à supprimer'
        obj.purged = (obj.purged + '\n' if obj.purged else '') + '%s : %s' % (
            timezone.localtime().strftime('%Y-%m-%d %H:%M'), done)
        obj.save(update_fields=['purged'])
        messages.success(request, 'Supprimé : %s.' % done)
        if mentions:
            messages.warning(request, 'Le nommant encore, à relire : %s.' % ', '.join(mentions[:20]))


@admin.register(UserPlan)
class UserPlanAdmin(ModelAdmin):
    list_display = ('user', 'payment_plan', 'paid', 'tier', 'expires', 'canceling', 'created')
    list_filter = ('paid', 'tier', 'canceling')
    search_fields = ('user__username', 'user__email', 'stripe_customer_id', 'stripe_subscription_id')
    raw_id_fields = ('user',)


@admin.register(PremiumGrant)
class PremiumGrantAdmin(ModelAdmin):
    form = PremiumGrantForm
    list_display = ('user', 'tool', 'active', 'current', 'expires', 'granted_by', 'created')
    list_filter = ('tool', 'active', 'expires')
    search_fields = ('user__username', 'user__email', 'note')
    autocomplete_fields = ('user',)
    list_select_related = ('user', 'granted_by')
    readonly_fields = ('granted_by', 'created', 'updated')
    fieldsets = (
        ('Accès offert', {'fields': ('user', 'tool', 'active', 'expires'),
                         'description': 'Accordez tous les avantages Premium ou seulement l’outil choisi. '
                                        'Ces accès ne créent ni paiement ni abonnement Stripe. '
                                        'Révoquer un accès offert ne résilie pas un abonnement payant.'}),
        ('Suivi interne', {'fields': ('note', 'granted_by', 'created', 'updated')}),
    )

    @admin.display(boolean=True, description='Valable maintenant')
    def current(self, obj):
        return obj.active and obj.user.is_active and (obj.expires is None or obj.expires >= timezone.now())

    def save_model(self, request, obj, form, change):
        if not change:
            obj.granted_by = request.user
        super().save_model(request, obj, form, change)


class HistoryAdmin(ModelAdmin):
    list_display = ('arxiv_id', 'user', 'lang', 'created')
    list_filter = ('lang',)
    search_fields = ('arxiv_id', 'user__username', 'user__email')
    raw_id_fields = ('user',)


class PaperHistoryAdmin(HistoryAdmin):
    list_display = ('arxiv_id', 'user', 'lang', 'created', 'outcome', 'failure')
    list_filter = ('outcome', 'lang')


admin.site.register(PaperHistory, PaperHistoryAdmin)
admin.site.register(PDFHistory, HistoryAdmin)


@admin.register(AIassistant)
class AIassistantAdmin(ModelAdmin):
    list_display = ('arxiv_id', 'user', 'query', 'lang', 'created')
    list_filter = ('lang',)
    search_fields = ('arxiv_id', 'query', 'user__username', 'user__email')
    raw_id_fields = ('user',)


@admin.register(SummaryPaper)
class SummaryPaperAdmin(ModelAdmin):
    list_display = ('paper', 'lang', 'created', 'updated')
    list_filter = ('lang',)
    search_fields = ('paper__arxiv_id', 'paper__title')
    raw_id_fields = ('paper',)


@admin.register(ArxivPaper)
class ArxivPaperAdmin(ModelAdmin):
    list_display = ('arxiv_id', 'title', 'category', 'published_arxiv', 'created')
    search_fields = ('arxiv_id', 'title')


@admin.register(DigestSubscription)
class DigestSubscriptionAdmin(ModelAdmin):
    list_display = ('user', 'name', 'categories', 'frequency', 'lang', 'active', 'last_sent')
    list_filter = ('active', 'frequency', 'lang')
    search_fields = ('user__username', 'user__email', 'categories', 'name')
    raw_id_fields = ('user',)
    exclude = ('profile_vector', 'profile_key', 'profile_labels')


@admin.register(ArxivBatch)
class ArxivBatchAdmin(ModelAdmin):
    list_display = ('day', 'papers', 'missing', 'fetched')
    ordering = ('-day',)


@admin.register(AnnouncedPaper)
class AnnouncedPaperAdmin(ModelAdmin):
    list_display = ('arxiv_id', 'title', 'announced', 'categories')
    list_filter = ('announced',)
    search_fields = ('arxiv_id', 'title', 'authors')


@admin.register(DigestFeedback)
class DigestFeedbackAdmin(ModelAdmin):
    list_display = ('subscription', 'arxiv_id', 'value', 'source', 'created')
    list_filter = ('value', 'source')
    search_fields = ('arxiv_id', 'subscription__user__username')
    exclude = ('vector',)


@admin.register(PressKitReport)
class PressKitReportAdmin(ModelAdmin):
    list_display = ('arxiv_id', 'lang', 'section', 'item', 'user', 'created', 'handled')
    list_filter = ('handled', 'section', 'lang')
    search_fields = ('arxiv_id', 'item', 'text', 'user__username')
    list_editable = ('handled',)


@admin.register(DigestEdition)
class DigestEditionAdmin(ModelAdmin):
    list_display = ('subscription', 'sent', 'days', 'candidates')
    raw_id_fields = ('subscription',)
    search_fields = ('subscription__user__username',)


@admin.register(DigestClick)
class DigestClickAdmin(ModelAdmin):
    list_display = ('subscription', 'arxiv_id', 'rank', 'target', 'burst', 'created')
    list_filter = ('target', 'burst')
    raw_id_fields = ('subscription', 'edition')
    search_fields = ('arxiv_id', 'subscription__user__username')


@admin.register(DigestItem)
class DigestItemAdmin(ModelAdmin):
    list_display = ('arxiv_id', 'lang', 'title', 'created')
    list_filter = ('lang',)
    search_fields = ('arxiv_id', 'title')


@admin.register(CategorySynthesis)
class CategorySynthesisAdmin(ModelAdmin):
    list_display = ('category', 'lang', 'day', 'papers', 'created')
    list_filter = ('lang', 'day')
    search_fields = ('category',)


@admin.register(EmailEvent)
class EmailEventAdmin(ModelAdmin):
    list_display = ('recipient', 'kind', 'created', 'message_id')
    list_filter = ('kind',)
    search_fields = ('recipient', 'message_id')
    readonly_fields = ('recipient', 'kind', 'message_id', 'details', 'created')

    def has_add_permission(self, request): return False


@admin.register(SuppressedEmail)
class SuppressedEmailAdmin(ModelAdmin):
    list_display = ('email', 'reason', 'created')
    search_fields = ('email',)


admin.site.register(Author, ModelAdmin)
admin.site.register(Vote, ModelAdmin)
admin.site.register(PaperAuthor, ModelAdmin)
admin.site.register(Search, ModelAdmin)
admin.site.register(PaperScore, ModelAdmin)


@admin.register(NeighbourFeedback)
class NeighbourFeedbackAdmin(ModelAdmin):
    list_display = ('ref', 'arxiv_id', 'user', 'created')
    search_fields = ('ref', 'arxiv_id')
admin.site.register(PaymentPlan, ModelAdmin)


@admin.register(ToolExample)
class ToolExampleAdmin(ModelAdmin):
    list_display = ('kind', 'lang', 'showcase_field', 'title', 'user', 'showcase', 'created')
    list_filter = ('kind', 'lang', 'showcase_field', 'showcase')
    list_editable = ('showcase_field',)
    fields = ('kind', 'lang', 'user', 'title', 'showcase_field', 'showcase', 'created')
    readonly_fields = ('kind', 'lang', 'user', 'title', 'created')
    actions = ('show', 'hide')

    def get_queryset(self, request):
        from django.db.models import Q
        from .teasers import SHOWCASE_TOOLS
        return super().get_queryset(request).filter(Q(user__is_staff=True) | Q(user__isnull=True, showcase=True),
                                                    kind__in=SHOWCASE_TOOLS, status='done')

    def has_add_permission(self, request):
        return False

    @admin.display(description='titre')
    def title(self, obj):
        data = obj.data()
        return data.get('title') or data.get('topic') or data.get('question') or data.get('project') or data.get('paper') or obj.key

    @admin.action(description='Montrer comme exemple (un seul par outil, langue et domaine)')
    def show(self, request, queryset):
        for row in queryset:
            Generated.objects.filter(kind=row.kind, lang=row.lang, showcase_field=row.showcase_field,
                                     showcase=True).exclude(pk=row.pk).update(showcase=False)
            Generated.objects.filter(pk=row.pk).update(showcase=True)

    @admin.action(description='Ne plus montrer comme exemple')
    def hide(self, request, queryset):
        queryset.update(showcase=False)


class PickledDataAdmin(ModelAdmin):
    formfield_overrides = {
        models.BinaryField: {'widget': forms.Textarea(attrs=dict(readonly=True))},
    }


admin.site.register(PickledData, PickledDataAdmin)


# --- AI usage and prices (usage.py) ----------------------------------------

class UsagePeriodFilter(admin.SimpleListFilter):
    title = 'période'
    parameter_name = 'periode'

    def lookups(self, request, model_admin):
        return [('7', '7 derniers jours'), ('30', '30 derniers jours'),
                ('90', '90 derniers jours'), ('all', 'Tout l’historique')]

    def queryset(self, request, queryset):
        if any(key.startswith('day__') for key in request.GET) or self.value() == 'all':
            return queryset
        days = int(self.value()) if self.value() in ('7', '30', '90') else 30
        today = timezone.localdate()
        return queryset.filter(day__gte=today - datetime.timedelta(days=days - 1), day__lte=today)

    def choices(self, changelist):
        dated = any(key.startswith('day__') for key in changelist.params)
        for value, label in self.lookup_choices:
            yield {'selected': not dated and (self.value() == value or not self.value() and value == '30'),
                   'query_string': changelist.get_query_string({'periode': value},
                       [k for k in changelist.params if k.startswith('day__')] + ['p']),
                   'display': label}


@admin.register(AIPrice)
class AIPriceAdmin(ModelAdmin):
    list_display = ('model', 'input_per_million', 'output_per_million')
    list_editable = ('input_per_million', 'output_per_million')
    search_fields = ('model',)


@admin.register(TdmDecision)
class TdmDecisionAdmin(ModelAdmin):
    list_display = ('domain', 'status', 'decided_by', 'updated')
    list_filter = ('status',)
    search_fields = ('domain', 'note')

    def save_model(self, request, obj, form, change):
        obj.decided_by = obj.decided_by or request.user.get_username()
        super().save_model(request, obj, form, change)


@admin.register(TdmCount)
class TdmCountAdmin(ModelAdmin):
    list_display = ('day', 'status', 'count')
    list_filter = ('status',)
    date_hierarchy = 'day'

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False


@admin.register(AIUsage)
class AIUsageAdmin(ModelAdmin):
    list_display = ('day', 'task', 'model', 'user', 'calls', 'prompt_tokens', 'completion_tokens', 'dollars')
    list_filter = (UsagePeriodFilter, 'task', 'model')
    date_hierarchy = 'day'
    search_fields = ('task', 'model', 'user__username', 'user__email')
    list_before_template = 'admin/summarizer/aiusage_summary.html'
    readonly_fields = [f.name for f in AIUsage._meta.fields]

    def has_add_permission(self, request):
        return False

    def get_urls(self):
        return [path('export.csv', self.admin_site.admin_view(self.export_csv),
                     name='summarizer_aiusage_export')] + super().get_urls()

    @admin.display(description='coût estimé ($)')
    def dollars(self, obj):
        cost = obj.cost(getattr(obj, '_admin_prices', None))
        return '—' if cost is None else '%.4f' % cost

    def export_csv(self, request):
        if not self.has_view_or_change_permission(request):
            raise PermissionDenied
        from django.contrib.admin.options import IncorrectLookupParameters
        try:
            cl = self.get_changelist_instance(request)
        except IncorrectLookupParameters:
            return HttpResponse('Filtres invalides.', status=400)
        prices = {p.model: p for p in AIPrice.objects.all()}
        response = HttpResponse(content_type='text/csv; charset=utf-8')
        response['Content-Disposition'] = 'attachment; filename="couts-api.csv"'
        response.write('\ufeff')
        writer = csv.writer(response)
        writer.writerow(['Jour', 'Tâche', 'Modèle', 'Utilisateur', 'Appels', 'Unités entrée', 'Unités sortie',
                         'Coût entrée USD', 'Coût sortie USD', 'Coût total USD', 'Tarif connu'])
        for row in cl.queryset.select_related('user').iterator():
            split = usage.costs(row, prices)
            # Keep spreadsheet cells as text if a username begins with a formula character.
            def cell(value):
                value = str(value)
                return "'" + value if value.startswith(('=', '+', '-', '@', '\t', '\r', '\n')) else value
            writer.writerow([row.day.isoformat(), cell(row.task), cell(row.model),
                             cell(row.user.username) if row.user else '', row.calls, row.prompt_tokens,
                             row.completion_tokens, *(['%.8f' % n for n in (*split, sum(split))]
                                                      if split is not None else ['', '', '']),
                             'oui' if split is not None else 'non'])
        return response

    def changelist_view(self, request, extra_context=None):
        response = super().changelist_view(request, extra_context)
        context = getattr(response, 'context_data', None)
        if context is None or 'cl' not in context:
            return response
        cl = context['cl']
        prices = {p.model: p for p in AIPrice.objects.all()}
        report = usage.summary(days=None, queryset=cl.queryset, prices=prices)
        def filtered(**updates):
            params = request.GET.copy()
            for key in ('p', 'all'):
                params.pop(key, None)
            for key, value in updates.items():
                params[key] = str(value)
            return '?' + params.urlencode()
        for row in report['tools']:
            tasks = [r['name'] for r in report['tasks']
                     if usage.TOOL_GROUPS.get(r['name'], r['name']) == row['name']]
            row['url'] = filtered(task__in=','.join(tasks or [row['name']]))
        for row in report['tasks']:
            row['url'] = filtered(task__exact=row['name'])
        for row in report['models']:
            row['url'] = filtered(model__exact=row['name'])
            price = usage.price_for(row['name'], prices)
            row['price_input'] = price.input_per_million if price else None
            row['price_output'] = price.output_per_million if price else None
        for row in report['combinations']:
            row['url'] = filtered(task__exact=row['task'], model__exact=row['model'])
        for row in report['users']:
            row['url'] = filtered(user__id__exact=row['user_id']) if row['user_id'] else filtered(user__isnull=True)
        for obj in cl.result_list:
            obj._admin_prices = prices
        presets = []
        for value, label in [('7', '7 jours'), ('30', '30 jours'), ('90', '90 jours'), ('all', 'Tout l’historique')]:
            params = request.GET.copy()
            for key in list(params):
                if key.startswith('day__') or key in ('periode', 'p', 'all'):
                    params.pop(key, None)
            params['periode'] = value
            presets.append((label, '?' + params.urlencode()))
        today = timezone.localdate()
        period = request.GET.get('periode', '30')
        days = int(period) if period in ('7', '30', '90') else 30
        dated = any(key.startswith('day__') for key in request.GET)
        first = report['first'] if dated or period == 'all' else today - datetime.timedelta(days=days - 1)
        context.update(usage=report, usage_presets=presets,
            usage_settings=reverse('admin:summarizer_sitesettings_changelist'),
            usage_export=reverse('admin:summarizer_aiusage_export') + filtered(),
            usage_prices=reverse('admin:summarizer_aiprice_changelist'),
            usage_date_from=request.GET.get('day__gte') or (first or today).isoformat(),
            usage_date_to=request.GET.get('day__lte') or ((report['last'] if dated else today) or today).isoformat(),
            usage_hidden=[(k, v) for k, values in request.GET.lists() for v in values
                          if not k.startswith('day__') and k not in ('p', 'all', 'periode')])
        return response


@admin.register(OutreachContact)
class OutreachContactAdmin(ModelAdmin):
    list_display = ('email', 'user', 'lang', 'status', 'created', 'sent')
    list_filter = ('status', 'lang')
    search_fields = ('email', 'user__username')
    readonly_fields = ('user', 'email', 'lang', 'subject', 'body', 'error', 'created', 'sent', 'status')
    actions = ('mark_replied', 'mark_bounced')

    def has_add_permission(self, request): return False

    def has_delete_permission(self, request, obj=None): return False

    @admin.action(description='Marquer une réponse reçue', permissions=['change'])
    def mark_replied(self, request, queryset):
        count = queryset.filter(status__in=('sent', 'dispatched', 'delivered')).update(status='replied')
        self.message_user(request, '%d réponse(s) enregistrée(s).' % count)

    @admin.action(description='Bloquer une adresse après rejet définitif confirmé', permissions=['change'])
    def mark_bounced(self, request, queryset):
        from . import mailcheck
        for row in queryset.exclude(status='unsubscribed'):
            mailcheck.suppress(row.email, 'outreach: hard bounce confirmed by administrator')
            row.status = 'bounced'
            row.save(update_fields=['status'])
        self.message_user(request, 'Adresses bloquées ; comptes conservés pour permettre une correction de leur email.')
