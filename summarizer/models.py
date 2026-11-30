from django.utils import timezone
import json

from django.db import models
from django.contrib.auth.models import User
from django.urls import reverse
from django.contrib.auth.models import AbstractUser

class PaymentPlan(models.Model):
    DURATION_CHOICES = [
        ('1M', '1 Month'),
        ('1Y', '1 Year'),
    ]
    name = models.CharField(max_length=50)
    price = models.DecimalField(max_digits=6, decimal_places=2)
    duration_choices = models.CharField(max_length=2, choices=DURATION_CHOICES)
    auto_renew = models.BooleanField(default=False)

class CustomUser(User):
    pass
    '''
    id = models.AutoField(primary_key=True)
    #user = models.OneToOneField(User, blank=True, null=True, on_delete=models.CASCADE)
    payment_plan = models.ForeignKey(PaymentPlan, on_delete=models.CASCADE, blank=True, null=True)
    paid = models.BooleanField(default=False)

    groups = models.ManyToManyField(
        'auth.Group',
        related_name='custom_users',
        blank=True,
        help_text='The groups this user belongs to. A user will get all permissions granted to each of their groups.',
        verbose_name='groups',
    )
    user_permissions = models.ManyToManyField(
        'auth.Permission',
        related_name='custom_users',
        blank=True,
        help_text='Specific permissions for this user.',
        verbose_name='user permissions',
    )
    '''
class UserPlan(models.Model):
    id = models.AutoField(primary_key=True)
    user = models.ForeignKey(User,blank=True, null=True, on_delete=models.CASCADE)
    payment_plan = models.ForeignKey(PaymentPlan, on_delete=models.CASCADE, blank=True, null=True)
    paid = models.BooleanField(default=False)
    #end of the paid period; None = no end (plans granted by hand in the admin)
    expires = models.DateTimeField(blank=True, null=True)
    #the subscriber cancelled: still paid until `expires`, not renewed after
    canceling = models.BooleanField(default=False)
    #which subscription: Premium+ also opens premium_tools.PLUS_TOOLS; set from the Stripe price (billing.sync_subscription)
    tier = models.CharField(max_length=10, default='premium', choices=(('premium', 'Premium'), ('plus', 'Premium+')))
    stripe_customer_id = models.CharField(max_length=100, blank=True, default='')
    stripe_subscription_id = models.CharField(max_length=100, blank=True, default='', db_index=True)
    #end of the free days of a first subscription (billing.TRIAL_DAYS), from Stripe; None without a trial
    trial_end = models.DateTimeField(blank=True, null=True)
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)

class PremiumGrant(models.Model):
    """An explicit administrative entitlement, independent of Stripe subscriptions."""
    from .premium_tools import TOOL_CHOICES

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='premium_grants', verbose_name='utilisateur')
    tool = models.CharField('accès accordé', max_length=32, choices=TOOL_CHOICES,
                           help_text='Premium+ complet ouvre tous les outils ; Premium complet tous sauf ceux de Premium+. Sinon, seul l’outil choisi est débloqué.')
    active = models.BooleanField('actif', default=True, help_text='Décochez pour révoquer cet accès offert.')
    expires = models.DateTimeField('date de fin', blank=True, null=True,
                                  help_text='Facultatif : sans date, l’accès reste valable jusqu’à sa révocation.')
    note = models.TextField('note interne', blank=True, help_text='Motif, partenariat ou référence interne ; non visible par l’utilisateur.')
    granted_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True,
                                   related_name='premium_grants_issued', editable=False, verbose_name='accordé par')
    created = models.DateTimeField('créé le', auto_now_add=True)
    updated = models.DateTimeField('modifié le', auto_now=True)

    class Meta:
        verbose_name = 'accès Premium offert'
        verbose_name_plural = 'accès Premium offerts'
        constraints = [models.UniqueConstraint(fields=('user', 'tool'), name='unique_user_premium_grant')]
        ordering = ('user__username', 'tool')

    def __str__(self):
        return '%s — %s' % (self.user, self.get_tool_display())


#class CustomUser(User):#add here if want to add CB info
    #address = models.CharField(max_length=100, blank=True)
    #phone_number = models.CharField(max_length=20, blank=True)
#    payment_plan = models.ForeignKey(PaymentPlan, on_delete=models.CASCADE, blank=True, null=True)
#    paid = models.BooleanField(default=False)
    #pass

class Author(models.Model):
    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=200)
    affiliation = models.CharField(max_length=300, blank=True, null=True)

    def __str__(self):
        return self.name+' '+self.affiliation

class PaperHistory(models.Model):
    id = models.AutoField(primary_key=True)
    arxiv_id = models.CharField(max_length=100)
    created = models.DateTimeField(auto_now_add=True)
    user = models.ForeignKey(User,blank=True, null=True, on_delete=models.CASCADE)
    ip_address = models.TextField(blank=True, null=True)
    lang = models.CharField(max_length=10,default='en')
    # how the run ended (consumers.queued_summary): failed runs give the day's quota back (access.run_quota)
    OUTCOMES = [('', 'en cours ou jamais lancé'), ('done', 'résumé livré'), ('failed', 'échec'),
                ('unavailable', 'source indisponible')]
    outcome = models.CharField('issue', max_length=12, blank=True, default='', choices=OUTCOMES)
    failure = models.CharField('erreur', max_length=200, blank=True, default='')

    def __str__(self):
        return self.arxiv_id#+' '+self.user.username

class PaperVisit(models.Model):
    """A paper in a user's reading history (personal_activity.py), independent of summary generation quotas:
    opened while signed in, or summarized at their request. A paper not summarized yet has no ArxivPaper row:
    it is kept by its id and the title its page showed."""
    READING = [('', ''), ('to_read', 'To read'), ('read', 'Read'), ('key', 'Key paper')]
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    arxiv_id = models.CharField(max_length=100, default='')
    paper = models.ForeignKey('ArxivPaper', blank=True, null=True, on_delete=models.CASCADE)
    title = models.TextField(blank=True, default='')
    visited = models.DateTimeField(blank=True, null=True, default=timezone.now)  # last opened
    requested = models.DateTimeField(blank=True, null=True)  # last summary request
    reading = models.CharField(max_length=10, blank=True, default='', choices=READING)  # also set in the user's collections
    marked = models.DateTimeField(blank=True, null=True)  # given a status from another tool before being opened
    note = models.TextField(blank=True, default='')  # the reader's own note, private
    hidden = models.BooleanField(default=False)  # taken out of the history by its reader, until opened again

    class Meta:
        constraints = [models.UniqueConstraint(fields=['user', 'arxiv_id'], name='unique_user_arxiv_visit')]
        indexes = [models.Index(fields=['user', '-visited'], name='visit_user_recent')]


class ToolUse(models.Model):
    """A shared result (a press kit, a journal club deck: one row per paper and options, read by everyone) that a
    user started, opened from its tool or edited: their Results in the dashboard list it (personal_activity.py)."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='tool_uses')
    row = models.ForeignKey('Generated', on_delete=models.CASCADE, related_name='uses')
    url = models.CharField(max_length=500)  # its page, with the options it was made with
    title = models.CharField(max_length=500, blank=True, default='')  # the paper or collection it is about
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('user', 'row')


class PageView(models.Model):
    """A page of the site opened in a browser (visits.py), for the staff activity page: which pages and tools people
    open, from where. Kept VISIT_DAYS days, ROBOT_DAYS for the robots. `visitor` is a hash of the IP address and the browser that changes every
    day, so a visit can be followed through the day but not from one day to the next, and the address is not kept."""
    created = models.DateTimeField(auto_now_add=True, db_index=True)
    user = models.ForeignKey(User, blank=True, null=True, on_delete=models.CASCADE)
    visitor = models.CharField(max_length=16)
    view = models.CharField(max_length=60)  # the url name
    path = models.CharField(max_length=300, blank=True, default='')  # empty for the pages of tokens (visits.PRIVATE)
    query = models.CharField(max_length=200, blank=True, default='')  # the search, on the search results
    referrer = models.CharField(max_length=100, blank=True, default='')  # another site's domain
    source = models.CharField(max_length=40, blank=True, default='')  # utm_source
    lang = models.CharField(max_length=5, blank=True, default='')
    first = models.BooleanField(default=False)  # without the visitor cookie: the first page of this browser
    human = models.BooleanField(default=False)  # the page was scrolled, touched or the mouse moved on it (visits.seen)


class ActivityState(models.Model):
    """What a user has seen of the news of the dashboard: what is new since their last visit, what they set aside."""
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='activity_state')
    seen = models.DateTimeField(blank=True, null=True)  # their last visit of the overview
    previous = models.DateTimeField(blank=True, null=True)  # the visit before: news found after it are marked new
    known = models.JSONField(default=dict)  # {news key: when it was first shown}
    dismissed = models.JSONField(default=list)  # news keys set aside


class PDFHistory(models.Model):
    id = models.AutoField(primary_key=True)
    arxiv_id = models.CharField(max_length=100)
    created = models.DateTimeField(auto_now_add=True)
    user = models.ForeignKey(User,blank=True, null=True, on_delete=models.CASCADE)
    ip_address = models.TextField(blank=True, null=True)
    lang = models.CharField(max_length=10,default='en')

    def __str__(self):
        return self.arxiv_id#+' '+self.user.username


class ArxivPaper(models.Model):
    id = models.AutoField(primary_key=True)
    arxiv_id = models.CharField(max_length=100, unique=True)
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)
    title = models.CharField(max_length=400, blank=True, null=True)
    abstract = models.TextField(blank=True, null=True)
    #summary = models.TextField(blank=True, null=True)
    #notes = models.TextField(blank=True, null=True)
    #longer_summary = models.TextField(blank=True, null=True)
    #blog = models.TextField(blank=True, null=True)
    authors = models.ManyToManyField(Author, blank=True, through='PaperAuthor')
    link_doi = models.URLField(blank=True, null=True)
    link_homepage = models.URLField(blank=True, null=True)
    published_arxiv = models.DateField(blank=True, null=True)
    journal_ref = models.CharField(max_length=200, blank=True, null=True)
    comments = models.TextField(blank=True, null=True)
    license = models.CharField(max_length=400, blank=True, null=True)
    category = models.CharField(max_length=100, blank=True, null=True)
    updated_arxiv = models.DateField(blank=True, null=True)
    closest_papers = models.ManyToManyField('self', through='PaperScore', symmetrical=False, related_name='closest_to')
    #total_votes = models.IntegerField(default=0)

    def __str__(self):
        return self.arxiv_id+' '+self.title

    def get_absolute_url(self):
        return reverse('arxividpage',args=[str(self.arxiv_id)])

    #def get_absolute_url2(self):
    #    return reverse('tree',args=[str(self.arxiv_id)])

class PaperScore(models.Model):
    id = models.AutoField(primary_key=True)
    from_paper = models.ForeignKey(ArxivPaper, on_delete=models.CASCADE, related_name='from_paper')
    to_paper = models.ForeignKey(ArxivPaper, on_delete=models.CASCADE, related_name='to_paper')
    score = models.FloatField()
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)
    active = models.BooleanField(default=True)

    def __str__(self):
        return 'From:'+self.from_paper.arxiv_id+' to '+self.to_paper.arxiv_id+' with score: '+str(self.score)

class Search(models.Model):
    id = models.AutoField(primary_key=True)
    query = models.TextField(blank=True, null=True)
    lang = models.CharField(max_length=10,default='en')
    created = models.DateTimeField(auto_now_add=True)
    user = models.ForeignKey(User, blank=True, null=True, on_delete=models.CASCADE)
    # a pasted link whose paper was not recognized (its title or words were searched instead): the sites to handle next
    link_unfound = models.BooleanField(default=False)

    def __str__(self):
        return self.query

class SummaryPaper(models.Model):
    id = models.AutoField(primary_key=True)
    paper = models.ForeignKey(ArxivPaper, on_delete=models.CASCADE)
    summary = models.TextField(blank=True, null=True)
    notes = models.TextField(blank=True, null=True)
    lay_summary = models.TextField(blank=True, null=True)
    blog = models.TextField(blank=True, null=True)
    keywords = models.TextField(blank=True, null=True)
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)
    lang = models.CharField(max_length=10,default='en')

    def __str__(self):
        return self.paper.arxiv_id+' ('+self.lang+') '+self.paper.title


class PaperAuthor(models.Model):
    id = models.AutoField(primary_key=True)
    author = models.ForeignKey(Author, on_delete=models.CASCADE)
    paper = models.ForeignKey(ArxivPaper, on_delete=models.CASCADE)
    author_order = models.PositiveSmallIntegerField()

    class Meta:
        unique_together = ('author', 'paper')
        ordering = ['author_order']

    def __str__(self):
        return self.paper.arxiv_id+' '+self.author.name+' ('+str(self.author_order)+')'

class Vote(models.Model):
    UP = 1
    DOWN = -1
    VOTE_CHOICES = (
        (UP, 'Up'),
        (DOWN, 'Down'),
    )
    id = models.AutoField(primary_key=True)
    vote = models.SmallIntegerField(choices=VOTE_CHOICES)
    paper = models.ForeignKey(ArxivPaper, on_delete=models.CASCADE)
    ip_address = models.TextField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    active = models.BooleanField(default=True)
    lang = models.CharField(max_length=10,default='en')
    user = models.ForeignKey(User, blank=True, null=True, on_delete=models.CASCADE)

    def __str__(self):
        return self.paper.arxiv_id+' '+str(self.vote)+' '+str(self.created_at)+' '+str(self.user)


class PickledData(models.Model):
    id = models.AutoField(primary_key=True)
    arxiv_id = models.CharField(max_length=100)
    docstore_pickle = models.BinaryField(editable=True)
    buffer = models.BinaryField(editable=True)
    index_to_docstore_id_pickle = models.BinaryField(editable=True)

    def __str__(self):
        return self.arxiv_id

class AIassistant(models.Model):
    id = models.AutoField(primary_key=True)
    arxiv_id = models.CharField(max_length=100)
    query = models.TextField(blank=True, null=True)
    response = models.TextField(blank=True, null=True)
    user = models.ForeignKey(User, blank=True, null=True, on_delete=models.CASCADE)
    ip_address = models.TextField(blank=True, null=True)
    created = models.DateTimeField(auto_now_add=True)
    active = models.BooleanField(default=True)
    lang = models.CharField(max_length=10,default='en')
    evidence = models.JSONField(blank=True, null=True)  # the claims of the answer and their passages (evidence.py)
    # the papers discussed (assistant.paper_set): a chat page conversation can change them along the way
    papers = models.TextField(blank=True, null=True)
    kind = models.CharField(max_length=10, default='answer', choices=[('answer', 'Answer'), ('table', 'Comparison table')])
    cost = models.PositiveSmallIntegerField(default=1)  # questions of the daily quota it used (a table: one per paper)
    model = models.CharField(max_length=60, blank=True, default='')  # the AI model that answered (activity.answer_quality)

    def __str__(self):
        return self.arxiv_id+' '+self.query

    @property
    def claims(self):
        return (self.evidence or {}).get('claims') or []

    @property
    def evidence_json(self):
        return json.dumps(self.evidence, ensure_ascii=False)


class ChatShare(models.Model):
    """A public, read-only link to a chat page conversation as it was when shared (see chat_page.share).
    The exchanges asked after upto stay private until the owner shares again; the owner can stop sharing."""
    token = models.CharField(max_length=32, unique=True)
    room = models.CharField(max_length=100)
    user = models.ForeignKey(User, blank=True, null=True, on_delete=models.CASCADE)
    ip_address = models.TextField(blank=True, null=True)  # the owner without an account, as AIassistant keeps it
    upto = models.DateTimeField()
    expires = models.DateTimeField(blank=True, null=True)  # the link stops working then; sharing again extends it
    created = models.DateTimeField(auto_now_add=True)
    active = models.BooleanField(default=True)

    def __str__(self):
        return '%s (%s)' % (self.token, self.room)


class ChatConversation(models.Model):
    """The name its owner gave to a chat page conversation (its room), shown in their recent conversations."""
    room = models.CharField(max_length=100)
    user = models.ForeignKey(User, blank=True, null=True, on_delete=models.CASCADE)
    ip_address = models.TextField(blank=True, null=True)  # the owner without an account, as AIassistant keeps it
    title = models.CharField(max_length=120)
    updated = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.title


class DigestSubscription(models.Model):
    """Email of new arXiv papers in the categories a user follows (Premium users may have several)."""
    FREQUENCIES = [('daily', 'Every weekday'), ('weekly', 'Once a week')]
    LEVELS = [('expert', 'Researcher'), ('general', 'Plain language')]
    # 'top': the best papers up to the plan's limit; the others (Premium, with a profile): every paper at least this close
    VOLUMES = [('top', 'Best papers'), ('high', 'Strict'), ('medium', 'Normal'), ('low', 'Broad')]
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='digests')
    name = models.CharField(max_length=80, blank=True, default='')
    categories = models.CharField(max_length=1500)  # comma-separated, e.g. "astro-ph.EP,cs.LG,biorxiv.neuroscience"
    keywords = models.CharField(max_length=500, blank=True, default='')  # comma-separated, optional filter
    lang = models.CharField(max_length=10, default='en')
    frequency = models.CharField(max_length=10, choices=FREQUENCIES, default='daily')
    weekday = models.PositiveSmallIntegerField(default=0)  # weekly digests: 0 = Monday ... 4 = Friday
    send_hour = models.PositiveSmallIntegerField(default=7)  # local hour, 0-23
    timezone = models.CharField(max_length=64, default='Europe/Paris')  # IANA name
    # Premium: papers ranked by closeness to a research profile, and followed authors
    profile = models.TextField(blank=True, default='')  # a few sentences describing the research
    reference_papers = models.CharField(max_length=500, blank=True, default='')  # comma-separated arXiv ids
    authors = models.CharField(max_length=1000, blank=True, default='')  # comma-separated full names
    profile_vector = models.BinaryField(blank=True, null=True)  # embedding of profile + reference papers
    profile_key = models.CharField(max_length=64, blank=True, default='')  # hash of what profile_vector was made from
    profile_labels = models.TextField(blank=True, default='')  # JSON: what each row of profile_vector stands for
    level = models.CharField(max_length=10, choices=LEVELS, default='expert')
    volume = models.CharField(max_length=10, choices=VOLUMES, default='top')
    bundle_alerts = models.BooleanField(default=False)  # Premium: scoop, citation, version and publication alerts come in it
    active = models.BooleanField(default=True)
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)
    last_sent = models.DateTimeField(blank=True, null=True)
    last_batch = models.DateField(blank=True, null=True)  # day of the latest arXiv announcement already sent

    CATCH_UP_HOURS = 3  # a missed hourly run is caught up, but never hours late at night
    LATE_BATCH_HOURS = 9  # a digest waits this long for a late arXiv announcement (07:00 until 16:00)

    class Meta:
        ordering = ('created', 'pk')

    def is_due(self, now, batch_stored=False):
        """True during the hours after the chosen local time, if this slot was not sent yet.

        batch_stored is when the latest arXiv announcement was stored (None while it is not): one stored after
        the catch-up hours keeps the slot open until LATE_BATCH_HOURS, so a late arXiv delays the digest
        instead of skipping it (3 November 2026, stored at 09:03 UTC after the 07:00 Paris digests gave up).
        """
        import datetime
        from zoneinfo import ZoneInfo
        try:
            tz = ZoneInfo(self.timezone)
        except Exception:
            tz = ZoneInfo('UTC')
        local_now = now.astimezone(tz)
        delay = (local_now.hour - self.send_hour) % 24
        if delay >= self.LATE_BATCH_HOURS:
            return False
        slot_start = (local_now - datetime.timedelta(hours=delay)).replace(minute=0, second=0, microsecond=0)
        if delay >= self.CATCH_UP_HOURS and (batch_stored is False or batch_stored is not None and
                                             batch_stored < slot_start + datetime.timedelta(hours=self.CATCH_UP_HOURS)):
            return False
        if slot_start.weekday() >= 5:  # arXiv announces nothing new for Saturday and Sunday
            return False
        if self.frequency == 'weekly' and slot_start.weekday() != self.weekday:
            return False
        return self.last_sent is None or self.last_sent < slot_start

    def is_late(self, now):
        """True once the catch-up hours of today's slot passed without it being sent (see digest.check_health)."""
        import datetime
        hours = self.hours_late(now)
        if hours < self.CATCH_UP_HOURS:
            return False
        slot = (now - datetime.timedelta(hours=hours)).replace(minute=0, second=0, microsecond=0)
        return self.created < slot and self.is_due(slot)

    def hours_late(self, now):
        """Hours since this digest's local send time today (0 to 23)."""
        from zoneinfo import ZoneInfo
        try:
            tz = ZoneInfo(self.timezone)
        except Exception:
            tz = ZoneInfo('UTC')
        return (now.astimezone(tz).hour - self.send_hour) % 24

    def category_list(self):
        return [c for c in (x.strip() for x in self.categories.split(',')) if c]

    def keyword_list(self):
        return [k for k in (x.strip().lower() for x in self.keywords.split(',')) if k]

    def reference_list(self):
        return [r for r in (x.strip() for x in self.reference_papers.split(',')) if r]

    def author_list(self):
        return [a for a in (x.strip() for x in self.authors.split(',')) if a]

    def __str__(self):
        return '%s: %s' % (self.user.username, self.name or self.categories)


class DigestItem(models.Model):
    """A new paper with its short plain-language blurb, generated once per language."""
    arxiv_id = models.CharField(max_length=100)
    lang = models.CharField(max_length=10, default='en')
    title = models.TextField()
    authors = models.TextField(blank=True, default='')
    categories = models.CharField(max_length=300, blank=True, default='')
    published = models.DateTimeField(blank=True, null=True)
    blurb = models.TextField()
    points = models.TextField(blank=True, default='')  # JSON {"contribution", "method", "result"} for researchers
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('arxiv_id', 'lang')

    def __str__(self):
        return '%s (%s)' % (self.arxiv_id, self.lang)


class DigestDelivery(models.Model):
    """Which paper was already sent to which subscriber, so no paper is sent twice."""
    subscription = models.ForeignKey(DigestSubscription, on_delete=models.CASCADE, related_name='deliveries')
    arxiv_id = models.CharField(max_length=100)
    sent = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('subscription', 'arxiv_id')


class DigestVector(models.Model):
    """Embedding of a new paper's title and abstract, to rank it against Premium research profiles."""
    arxiv_id = models.CharField(max_length=100, unique=True)
    vector = models.BinaryField()
    created = models.DateTimeField(auto_now_add=True, db_index=True)


class ArxivBatch(models.Model):
    """One daily arXiv announcement, stored once every archive feed of that day was read (or, late, most of them)."""
    day = models.DateField(unique=True)  # the date arXiv gives the announcement (New York time)
    papers = models.PositiveIntegerField(default=0)
    # archives still unread when the batch was accepted without them (see digest.PARTIAL_AFTER)
    missing = models.CharField(max_length=300, blank=True, default='')
    fetched = models.DateTimeField(auto_now_add=True)

    def missing_list(self):
        return [a for a in self.missing.split(',') if a]

    def __str__(self):
        return '%s (%d papers)' % (self.day, self.papers)


class ArxivFetch(models.Model):
    """One reading of the announcement feeds, kept 30 days: when a batch came late, which archives held it back."""
    day = models.DateField()  # the announcement expected
    at = models.DateTimeField(auto_now_add=True, db_index=True)
    on_time = models.PositiveSmallIntegerField(default=0)  # arXiv archives already on that day
    stale = models.CharField(max_length=300, blank=True, default='')  # archives still on an older day
    failed = models.CharField(max_length=300, blank=True, default='')  # archives that could not be read
    papers = models.PositiveIntegerField(default=0)  # papers of that day stored so far
    stored = models.BooleanField(default=False)  # the batch was stored by this reading


class AnnouncedPaper(models.Model):
    """A new or cross-listed paper of a daily arXiv announcement, from its RSS feeds."""
    arxiv_id = models.CharField(max_length=100, unique=True)
    announced = models.DateField(db_index=True)
    title = models.TextField()
    abstract = models.TextField(blank=True, default='')
    authors = models.TextField(blank=True, default='')  # JSON list of names
    categories = models.CharField(max_length=300, blank=True, default='')  # comma-separated
    venue = models.CharField(max_length=300, blank=True, default='')  # the journal of a journal paper

    def __str__(self):
        return '%s (%s)' % (self.arxiv_id, self.announced)


class DigestFeedback(models.Model):
    """"More like this" (+1) or "less like this" (-1) on a paper of a digest, or a click on it (+1), steering its ranking."""
    SOURCES = [('vote', 'More or less like this'), ('click', 'Opened from the email')]
    subscription = models.ForeignKey(DigestSubscription, on_delete=models.CASCADE, related_name='feedback')
    arxiv_id = models.CharField(max_length=100)
    value = models.SmallIntegerField()
    source = models.CharField(max_length=10, choices=SOURCES, default='vote')
    vector = models.BinaryField(blank=True, null=True)  # the paper's embedding, kept after DigestVector is cleaned up
    created = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('subscription', 'arxiv_id')


class DigestEdition(models.Model):
    """One digest email: the announcements it covered and the papers it showed, in order, for its web page."""
    subscription = models.ForeignKey(DigestSubscription, on_delete=models.CASCADE, related_name='editions')
    sent = models.DateTimeField(db_index=True)
    days = models.CharField(max_length=200)  # comma-separated ISO dates of the announcements
    papers = models.TextField(default='[]')  # JSON list of the arxiv_ids in the email, in order
    scores = models.TextField(default='[]')  # JSON list of their closeness (None without a ranking), same order
    candidates = models.PositiveIntegerField(default=0)  # papers of its categories that matched (keywords included)

    class Meta:
        ordering = ('-sent',)

    def day_list(self):
        import datetime
        return [datetime.date.fromisoformat(d) for d in self.days.split(',') if d]


class DigestClick(models.Model):
    """A link of a digest email followed, with the paper's rank in it, to measure how good the ranking is."""
    subscription = models.ForeignKey(DigestSubscription, on_delete=models.CASCADE, related_name='clicks')
    edition = models.ForeignKey(DigestEdition, on_delete=models.SET_NULL, null=True, blank=True, related_name='clicks')
    arxiv_id = models.CharField(max_length=100)
    rank = models.PositiveSmallIntegerField(default=0)  # 1 = first paper of the email, 0 = outside the ranked list
    target = models.CharField(max_length=10, default='summary')  # summary, abs, pdf
    burst = models.BooleanField(default=False)  # one of many links opened within seconds: a mail scanner, not a reader
    created = models.DateTimeField(auto_now_add=True, db_index=True)


class CategorySynthesis(models.Model):
    """What happened in one arXiv category over the last 7 days, written once and shared by every digest."""
    category = models.CharField(max_length=100)
    lang = models.CharField(max_length=10)
    day = models.DateField()
    content = models.TextField()  # JSON: {"trends": [{"title", "text"}], "notable": [arxiv_id, ...]}
    papers = models.PositiveIntegerField(default=0)  # how many papers it was written from
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('category', 'lang', 'day')

    def __str__(self):
        return '%s %s (%s)' % (self.category, self.day, self.lang)


class PaperText(models.Model):
    """Text of a paper as given to the language model (see paper_source.py)."""
    SOURCES = [('html', 'arXiv HTML'), ('xml', 'Publisher XML (JATS or TEI)'), ('pdf', 'PDF'),
               ('abstract', 'Metadata and abstract only'), ('index', 'Rebuilt from FAISS index'),
               ('index_kept', 'Short FAISS index text, the paper could not be read again'),
               ('forgotten', 'Read under the TDM exception, then forgotten (see tdm.py)')]
    arxiv_id = models.CharField(max_length=100, unique=True)
    text = models.TextField()
    source = models.CharField(max_length=10, choices=SOURCES)
    updated = models.DateTimeField(auto_now=True)

    def __str__(self):
        return '%s (%s)' % (self.arxiv_id, self.source)


class ExternalPaper(models.Model):
    """Metadata of a paper from another source than arXiv, as sources.py found it (refreshed once a day)."""
    key = models.CharField(max_length=100, unique=True)  # 'doi_10.1093--mnras--stad1234', 'hal_hal-01234567'...
    source = models.CharField(max_length=20)  # biorxiv, medrxiv, osf, hal, europepmc, openalex, crossref
    doi = models.CharField(max_length=300, blank=True, default='')
    metadata = models.TextField(blank=True, default='')  # JSON, see sources._paper
    fetched = models.DateTimeField(blank=True, null=True)

    def __str__(self):
        return '%s (%s)' % (self.key, self.source)


class PaperEmbedding(models.Model):
    """One vector per paper, from its title and abstract (see similar.py)."""
    arxiv_id = models.CharField(max_length=100, unique=True)
    category = models.CharField(max_length=100, blank=True, db_index=True)
    model = models.CharField(max_length=60)
    vector = models.BinaryField()
    updated = models.DateTimeField(auto_now=True)

    def __str__(self):
        return '%s (%s)' % (self.arxiv_id, self.model)


class ReactivationEmail(models.Model):
    """One-off email to accounts whose activation email never arrived (see reactivation.py)."""
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    email = models.EmailField()
    sent = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return '%s (%s)' % (self.email, self.sent)


class ConversionEmail(models.Model):
    """An email sent once to help a free account or a trial decide (conversion_emails.py): 'trial_result' the day
    after a free try of a tool (key: the Generated row), 'trial_ending' two days before a Stripe trial ends (key: the
    subscription), 'welcome' the day after signing up and 'announce' once to older members (the free tries left),
    'optout' when the user asked for no more of them."""
    KINDS = [('trial_result', 'Après un essai gratuit'), ('trial_ending', 'Fin de l’essai Premium'),
             ('welcome', 'Bienvenue (essais gratuits)'), ('announce', 'Annonce des essais gratuits'), ('optout', 'Désinscrit')]
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='conversion_emails')
    kind = models.CharField(max_length=20, choices=KINDS)
    key = models.CharField(max_length=100, blank=True, default='')
    sent = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('user', 'kind', 'key')
        verbose_name = 'e-mail de conversion'
        verbose_name_plural = 'e-mails de conversion'

    def __str__(self):
        return '%s %s %s' % (self.user_id, self.kind, self.key)


class SuppressedEmail(models.Model):
    """Address we never write to again: hard bounce or complaint (see mailcheck.py)."""
    email = models.EmailField(unique=True)
    reason = models.CharField(max_length=200, blank=True)
    created = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return '%s (%s)' % (self.email, self.reason)


class EmailEvent(models.Model):
    """A delivery event CloudMailin posts after accepting an email: dispatch, delivery, bounce... (mail_events.py)."""
    recipient = models.CharField(max_length=254, db_index=True)
    kind = models.CharField(max_length=40)
    message_id = models.CharField(max_length=200, blank=True)
    details = models.JSONField(default=dict, blank=True)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ('-created',)
        verbose_name = "événement d'envoi"
        verbose_name_plural = "événements d'envoi"

    def __str__(self):
        return '%s %s' % (self.recipient, self.kind)


class SiteSettings(models.Model):
    """Quotas and AI models, edited in the admin. A single row; read it with SiteSettings.current()."""
    anonymous_runs_per_day = models.PositiveIntegerField('résumés par jour (sans compte)', default=1,
        help_text='Nouveaux résumés par jour et par adresse IP, sans compte.')
    free_runs_per_day = models.PositiveIntegerField('résumés par jour (compte gratuit)', default=10,
        help_text='Nouveaux résumés par jour et par compte, sans Premium. Premium : illimité.')
    chat_anonymous_per_day = models.PositiveIntegerField('questions par jour (sans compte)', default=30)
    chat_user_per_day = models.PositiveIntegerField('questions par jour (compte gratuit)', default=100)
    chat_paid_per_day = models.PositiveIntegerField('questions par jour (Premium)', default=500)
    model_free = models.CharField('modèle IA gratuit', max_length=100, default='gpt-6-luna',
        help_text='Résumés, assistant et sélection des comptes gratuits. Identifiant exact de l’API OpenAI.')
    model_paid = models.CharField('modèle IA Premium', max_length=100, default='gpt-6.1-sol',
        help_text='Résumés et assistant des comptes Premium. Identifiant exact de l’API OpenAI.')
    model_tts = models.CharField('modèle de synthèse vocale', max_length=100, default='gpt-4o-mini-tts',
        help_text='Sélection du matin audio Premium. Identifiant exact de l’API OpenAI (audio/speech).')
    tts_voice = models.CharField('voix', max_length=40, default='alloy')
    free_readings_per_day = models.PositiveIntegerField('niveaux de lecture par jour (compte gratuit)', default=3,
        help_text='Nouvelles versions « expliqué simplement / traduit » par jour et par compte, sans Premium. Premium : illimité.')
    anonymous_readings_per_day = models.PositiveIntegerField('niveaux de lecture par jour (sans compte)', default=1,
        help_text='Nouvelles versions « expliqué simplement / traduit » par jour et par adresse IP, sans compte.')
    updated = models.DateTimeField(auto_now=True)

    _cached = None
    _cached_at = 0.0
    CACHE_SECONDS = 30

    class Meta:
        verbose_name = 'réglages du site'
        verbose_name_plural = 'réglages du site'

    def __str__(self):
        return 'Réglages du site'

    def save(self, *args, **kwargs):
        self.pk = 1
        super().save(*args, **kwargs)
        SiteSettings.clear_cache()

    @classmethod
    def clear_cache(cls):
        cls._cached = None

    @classmethod
    def current(cls):
        """The settings row, cached per process for CACHE_SECONDS so other dynos follow quickly."""
        import time
        now = time.monotonic()
        if cls._cached is None or now - cls._cached_at > cls.CACHE_SECONDS:
            cls._cached = cls.objects.get_or_create(pk=1)[0]
            cls._cached_at = now
        return cls._cached


class Guide(models.Model):
    """A guide edited in the admin. It replaces content/guides/<lang>/<slug>.md when both exist (see guides.py)."""
    lang = models.CharField('langue', max_length=10, choices=[('en', 'English'), ('fr', 'Français')], default='en')
    slug = models.SlugField(max_length=200)
    title = models.CharField('titre', max_length=300)
    description = models.CharField(max_length=300, help_text='Une phrase, 160 caractères au plus (meta description).')
    body = models.TextField('contenu', help_text='Markdown.')
    date = models.DateField('publié le')
    updated = models.DateField('mis à jour le', blank=True, null=True)
    draft = models.BooleanField('brouillon', default=True, help_text='Les brouillons ne sont visibles que par le staff.')
    product = models.BooleanField('page comparatif', default=False,
        help_text='Ajoute SummarizePaper en SoftwareApplication dans le balisage (comparatifs).')
    extra = models.TextField('front matter avancé', blank=True,
        help_text='YAML optionnel pour faq, sources et dataset, comme dans les fichiers Markdown.')
    modified = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('lang', 'slug')
        ordering = ('-date',)
        verbose_name = 'article de blog'
        verbose_name_plural = 'articles de blog'

    def __str__(self):
        return '%s (%s)' % (self.title, self.lang)

    def extra_meta(self):
        import yaml
        meta = yaml.safe_load(self.extra) if self.extra.strip() else {}
        if not isinstance(meta, dict):
            raise ValueError('the advanced front matter must be a YAML mapping')
        return meta

    def clean(self):
        from django.core.exceptions import ValidationError
        try:
            self.extra_meta()
        except Exception as e:
            raise ValidationError({'extra': 'YAML invalide : %s' % e})


class Generated(models.Model):
    """A model-written result made in the background (see generated.py): press kit, reading level, comparison...

    One row per kind, key and language, shared by every reader unless `user` is set (private results).
    """
    STATUSES = [('pending', 'En cours'), ('done', 'Prêt'), ('failed', 'Échec'), ('no_source', 'Source indisponible')]
    kind = models.CharField(max_length=20)
    key = models.CharField(max_length=200)
    lang = models.CharField(max_length=10, default='en')
    user = models.ForeignKey(User, blank=True, null=True, on_delete=models.CASCADE)
    status = models.CharField(max_length=10, choices=STATUSES, default='pending')
    step = models.CharField(max_length=40, blank=True, default='')  # what the background work is doing now
    content = models.TextField(blank=True, default='')  # JSON
    error = models.TextField(blank=True, default='')
    share_token = models.CharField(max_length=32, blank=True, default='', db_index=True)  # read-only public link (see result_share.py)
    share_expires = models.DateTimeField(blank=True, null=True)
    showcase = models.BooleanField('exemple sur la page de l’outil', default=False,
        help_text='Le début du résultat est montré à ceux qui n’ont pas l’outil (teasers.py). Seulement les résultats '
                  'd’un compte staff : jamais la recherche de quelqu’un d’autre.')
    showcase_field = models.CharField('domaine de l’exemple', max_length=10, blank=True, default='',
        choices=[('astro', 'Astrophysique'), ('cs', 'Informatique et IA'), ('bio', 'Biologie et médecine')],
        help_text='Montré en priorité aux visiteurs de ce domaine (teasers.FIELDS).')
    trial = models.BooleanField('essai gratuit', default=False,
        help_text='La recherche offerte une fois par outil à un compte gratuit : il en voit les premiers résultats.')
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('kind', 'key', 'lang')
        indexes = [models.Index(fields=['kind', 'user', '-created'])]

    def data(self):
        import json
        return json.loads(self.content) if self.content else {}

    def running(self):
        """Its background work is still going on (generated.STALE): deleting it now would waste that work."""
        from .generated import STALE
        return self.status == 'pending' and self.updated > timezone.now() - STALE

    def __str__(self):
        return '%s %s (%s, %s)' % (self.kind, self.key, self.lang, self.status)


class ToolExample(Generated):
    """The finished results of staff accounts that a Premium tool's page can show as its example (teasers.py)."""
    class Meta:
        proxy = True
        verbose_name = 'exemple d’outil'
        verbose_name_plural = 'exemples des outils'


class Collection(models.Model):
    """A user's folder of papers, to compare them, chat with them and export them."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='paper_collections')
    name = models.CharField(max_length=120)
    template = models.CharField(max_length=20, default='general')  # the columns of the comparison table (library.TEMPLATES)
    custom_columns = models.TextField(blank=True, default='')  # JSON [{"label": ..., "hint": ...}], after the template's
    watch = models.BooleanField(default=False)  # its papers are followed: citation and version alerts (Premium)
    share_token = models.CharField(max_length=32, blank=True, default='', db_index=True)  # read-only public link
    share_expires = models.DateTimeField(blank=True, null=True)
    share_notes = models.BooleanField(default=False)  # the shared page shows the owner's notes
    invite_token = models.CharField(max_length=32, blank=True, default='', db_index=True)  # joins as an editor
    bib_token = models.CharField(max_length=32, blank=True, default='', db_index=True)  # its .bib for Overleaf (library.bib_feed)
    bib_read = models.DateTimeField(blank=True, null=True)  # when that .bib was last fetched (by Overleaf's Refresh)
    # the Zotero collection it is synced with (zotero.py): its key, and the library ('users/1', 'groups/2') it is in
    zotero_key = models.CharField(max_length=20, blank=True, default='')
    zotero_library = models.CharField(max_length=40, blank=True, default='')
    zotero_synced = models.DateTimeField(blank=True, null=True)
    zotero_removed = models.TextField(blank=True, default='')  # items of papers removed here, to take out of it at the next sync
    zotero_version = models.PositiveBigIntegerField(default=0)  # the library version read by the last sync: the next reads what changed since
    zotero_lang = models.CharField(max_length=10, blank=True, default='')  # the language of the notes written by the nightly sync
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ('-updated',)

    def __str__(self):
        return '%s: %s' % (self.user.username, self.name)


class CollectionPaper(models.Model):
    READING = [('', ''), ('to_read', 'To read'), ('read', 'Read'), ('key', 'Key paper')]
    collection = models.ForeignKey(Collection, on_delete=models.CASCADE, related_name='papers')
    arxiv_id = models.CharField(max_length=100)
    title = models.TextField(blank=True, default='')
    authors = models.TextField(blank=True, default='')
    note = models.TextField(blank=True, default='')
    tags = models.CharField(max_length=300, blank=True, default='')  # comma-separated
    reading = models.CharField(max_length=10, blank=True, default='', choices=READING)
    selected = models.BooleanField(default=True)  # read by the comparison table, the open questions and the chat
    position = models.PositiveIntegerField(default=0)  # the order its owner gave; papers never moved keep 0
    zotero_key = models.CharField(max_length=20, blank=True, default='')  # its item in the synced Zotero collection
    cite_key = models.CharField(max_length=100, blank=True, default='')  # its BibTeX key, kept once given (library.collection_bib)
    changed = models.DateTimeField(blank=True, null=True)  # its note, tags or reading status last changed here
    added = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('collection', 'arxiv_id')
        ordering = ('position', 'added', 'pk')

    def __str__(self):
        return '%s in %s' % (self.arxiv_id, self.collection.name)


class ConferenceProgram(models.Model):
    """A conference program read once (conference.py): its talks, ranked then for one researcher or several
    (Generated rows of kind 'conference' point to it), with each team member's plans and notes."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='conference_programs')
    name = models.CharField(max_length=200, blank=True, default='')
    source = models.CharField(max_length=500, blank=True, default='')  # the link it was read from
    timezone = models.CharField(max_length=60, blank=True, default='')  # IANA name of its times, when known
    talks = models.TextField(default='[]')  # JSON list, see conference.clean_talk
    vectors = models.BinaryField(blank=True, null=True)  # the talks' embeddings, in order (float32)
    vector_key = models.CharField(max_length=64, blank=True, default='')
    read = models.TextField(blank=True, default='')  # JSON {'chars', 'total', 'last'} when the program was cut
    team_token = models.CharField(max_length=32, blank=True, default='', db_index=True)  # joins the team
    # 'indico' or 'feed' (read again while the conference comes and goes on: conference.refresh), 'page', 'pdf', 'text'
    source_kind = models.CharField(max_length=10, blank=True, default='')
    refreshed = models.DateTimeField(blank=True, null=True)
    first_day = models.DateField(blank=True, null=True)  # of its dated talks
    last_day = models.DateField(blank=True, null=True)
    changes = models.TextField(blank=True, default='')  # JSON list, see conference.refresh
    quiet = models.TextField(blank=True, default='')  # JSON list of the ids of the users who want no change emails
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ('-created',)

    def talk_list(self):
        return json.loads(self.talks or '[]')

    def change_list(self):
        return json.loads(self.changes or '[]')

    def quiet_ids(self):
        return json.loads(self.quiet or '[]')

    def __str__(self):
        return self.name or 'Program %s' % self.pk


class ConferenceMember(models.Model):
    """Someone going to the conference with the program's owner: sees the program and who goes where."""
    program = models.ForeignKey(ConferenceProgram, on_delete=models.CASCADE, related_name='members')
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='conference_teams')
    added = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('program', 'user')
        ordering = ('added',)


class ConferenceMark(models.Model):
    """What one person plans for a talk ('going', 'seen', 'skip' or '') and their private note on it."""
    STATES = [('', ''), ('going', 'Going'), ('seen', 'Seen'), ('skip', 'Not for me')]
    program = models.ForeignKey(ConferenceProgram, on_delete=models.CASCADE, related_name='marks')
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='conference_marks')
    talk = models.CharField(max_length=20)  # the talk's id in program.talks
    state = models.CharField(max_length=10, blank=True, default='', choices=STATES)
    note = models.TextField(blank=True, default='')
    updated = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('program', 'user', 'talk')


class CollectionMember(models.Model):
    """Someone who edits a collection with its owner: papers, notes, tags, order, analyses (library.editable)."""
    collection = models.ForeignKey(Collection, on_delete=models.CASCADE, related_name='members')
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='shared_collections')
    added = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('collection', 'user')
        ordering = ('added',)


class FollowedPaper(models.Model):
    """A paper whose new citations a Premium user is told about (see citations.py)."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='followed_papers')
    arxiv_id = models.CharField(max_length=100)  # without version, arXiv form ('2101.00001', 'hep-th/9901001')
    title = models.TextField(blank=True, default='')
    known = models.TextField(blank=True, default='')  # JSON list of the citing papers already reported
    pending = models.TextField(blank=True, default='')  # JSON list of citing papers not emailed yet
    mine = models.BooleanField(default=False)  # the user's own paper, not only one they watch
    free = models.BooleanField(default=False)  # the one own paper a free account follows (citations.own_view)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('user', 'arxiv_id')
        ordering = ('-created',)

    def __str__(self):
        return '%s follows %s' % (self.user.username, self.arxiv_id)


class CitationCache(models.Model):
    """The citing papers of an arXiv paper, from Semantic Scholar, refreshed once a day at most."""
    arxiv_id = models.CharField(max_length=100, unique=True)
    citing = models.TextField(blank=True, default='')  # JSON {paperId: {title, arxiv_id, date, authors, contexts, intents}}
    total = models.PositiveIntegerField(default=0)
    # 'ads' or 's2': where `citing` came from, kept even when there are no citations to tell it by their ids
    source = models.CharField(max_length=10, blank=True, default='')
    checked = models.DateTimeField(blank=True, null=True)
    # the cited paper itself, for the model judging its citations and to tell self-citations
    authors = models.TextField(blank=True, default='')  # JSON list of names, '' until looked up
    abstract = models.TextField(blank=True, default='')
    doi = models.CharField(max_length=200, blank=True, default='')  # its journal version, to find it in bibliographies
    # JSON list of the citing papers Semantic Scholar has and ADS does not: often a wrong match, or not linked yet
    unmatched = models.TextField(blank=True, default='')

    def __str__(self):
        return '%s (%d citations)' % (self.arxiv_id, self.total)


class CitationContext(models.Model):
    """The sentences of a citing arXiv paper around its citation of a followed paper, read from its arXiv HTML
    when Semantic Scholar has none; an empty list once tried and not found."""
    cited = models.CharField(max_length=100)
    citing = models.CharField(max_length=120)  # see citations.identity
    contexts = models.TextField(default='[]')
    checked = models.DateTimeField()

    class Meta:
        unique_together = ('cited', 'citing')


class CitationVerdict(models.Model):
    """What a citing paper does with a followed paper, judged once from the citation sentences and shared by
    every follower; the one-sentence note is written per language."""
    cited = models.CharField(max_length=100)
    citing = models.CharField(max_length=120)  # see citations.identity
    stance = models.CharField(max_length=20)
    confidence = models.CharField(max_length=10, default='low')
    notes = models.JSONField(default=dict)  # {lang: note}
    basis = models.CharField(max_length=16, blank=True, default='')  # the sentences judged (citations.basis)
    # 'reader' once an author of the cited paper corrected it: kept whatever the sentences
    source = models.CharField(max_length=10, blank=True, default='')
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('cited', 'citing')


class CitationCorrection(models.Model):
    """A reader's correction of a verdict: shown to them instead of the model's, and read by citations_calibrate."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='citation_corrections')
    cited = models.CharField(max_length=100)
    citing = models.CharField(max_length=120)  # see citations.identity
    stance = models.CharField(max_length=20)  # what the reader says it does
    model_stance = models.CharField(max_length=20, blank=True, default='')  # what the model had said
    created = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('user', 'cited', 'citing')


class CitationPreference(models.Model):
    """How often a user hears about new citations, and whether a paper contesting one of theirs is sent at once."""
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='citation_preference')
    every = models.PositiveSmallIntegerField(default=7)  # days: 1, 7 or 30
    urgent = models.BooleanField(default=True)


class CitationAuthorWatch(models.Model):
    """An ORCID iD or arXiv author identifier whose papers a user follows as their own, new ones included."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='citation_author_watches')
    ident = models.CharField(max_length=100)
    checked = models.DateTimeField(blank=True, null=True)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('user', 'ident')


class CitationAlertLog(models.Model):
    """When a user was last emailed about new citations."""
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    sent = models.DateTimeField()


class CitationAlertHistory(models.Model):
    """Private snapshot of a citation alert, independent of live caches and follows."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='citation_alert_history')
    sent = models.DateTimeField()
    lang = models.CharField(max_length=10)
    count = models.PositiveIntegerField(default=0)
    papers = models.JSONField(default=list)

    class Meta:
        ordering = ('-sent', '-pk')
        constraints = [models.UniqueConstraint(fields=('user', 'sent'), name='unique_citation_alert_delivery')]


class PaperAudio(models.Model):
    """A paper's title and blurb read aloud, shared by every Premium digest that lists it (see audio.py)."""
    arxiv_id = models.CharField(max_length=100)
    lang = models.CharField(max_length=10)
    mp3 = models.BinaryField()
    created = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        unique_together = ('arxiv_id', 'lang')


def zotero_cipher():
    """Encrypts the Zotero keys at rest: ZOTERO_KEY_SECRET, or SECRET_KEY when it is empty."""
    import base64
    import hashlib
    from cryptography.fernet import Fernet
    from django.conf import settings
    secret = getattr(settings, 'ZOTERO_KEY_SECRET', '') or settings.SECRET_KEY
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(('zotero-key:' + secret).encode()).digest()))


class ZoteroAccount(models.Model):
    """A Premium user's Zotero library, read and written through the web API (see zotero.py)."""
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='zotero')
    library_id = models.CharField(max_length=40)  # the numeric userID shown on zotero.org/settings/keys
    secret = models.TextField(blank=True, default='')  # the API key, encrypted (zotero_cipher)
    username = models.CharField(max_length=100, blank=True, default='')  # for the links to zotero.org
    library = models.CharField(max_length=40, blank=True, default='')  # '' the personal library, 'groups/<id>' a group's
    library_name = models.CharField(max_length=200, blank=True, default='')
    inbox = models.CharField(max_length=20, blank=True, default='')  # the collection single papers go to ('' the library root)
    inbox_name = models.CharField(max_length=200, blank=True, default='')
    created = models.DateTimeField(auto_now_add=True)

    @property
    def api_key(self):
        from cryptography.fernet import InvalidToken
        try:
            return zotero_cipher().decrypt(self.secret.encode()).decode() if self.secret else ''
        except InvalidToken:  # SECRET_KEY changed: the library must be connected again
            return ''

    @api_key.setter
    def api_key(self, value):
        self.secret = zotero_cipher().encrypt(value.encode()).decode()

    def prefix(self):
        """The path of the library in the API: 'users/123' or 'groups/456'."""
        return self.library or 'users/%s' % self.library_id


class TermWeek(models.Model):
    """How many papers submitted in one week (first versions, from Monday) used each term, for one scope: '*' (all
    of arXiv), an archive (cs), a category (cs.LG), bioRxiv or medRxiv or one of their categories (see trends.py).
    Terms used by fewer than 2 papers are left out. A large week is split by a hash of the term into `parts` rows,
    so the history of one term reads one small row per week."""
    scope = models.CharField(max_length=60)
    week = models.DateField()
    part = models.PositiveSmallIntegerField(default=0)
    parts = models.PositiveSmallIntegerField(default=1)
    papers = models.PositiveIntegerField(default=0)
    counts = models.TextField()  # JSON {term: papers}

    class Meta:
        unique_together = ('scope', 'week', 'part')


class TrendPaper(models.Model):
    """A paper of the last weeks counted by the rising topics: their examples, teams and lists of papers."""
    key = models.CharField(max_length=100, unique=True)  # arXiv id without version, or bioRxiv/medRxiv DOI key
    week = models.DateField(db_index=True)
    day = models.DateField()  # submission of version 1, or bioRxiv/medRxiv posting
    title = models.TextField()
    abstract = models.TextField(blank=True, default='')
    authors = models.TextField(blank=True, default='')  # JSON list of names
    categories = models.CharField(max_length=300, blank=True, default='')  # comma-separated


class RisingTopics(models.Model):
    """The topics rising in one scope (see TermWeek) in the week of submissions starting on `day`, in plain language."""
    scope = models.CharField(max_length=60)
    lang = models.CharField(max_length=10)
    day = models.DateField()
    content = models.TextField()  # JSON {"topics": [...]}, see trends.write
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('scope', 'lang', 'day')


class Letter(models.Model):
    """A weekly article on one theme ('AI this week'), written from the week's arXiv papers (see letters.py)."""
    topic = models.CharField(max_length=20)
    lang = models.CharField(max_length=10)
    day = models.DateField()  # the Monday announcement it was written after
    title = models.CharField(max_length=300)
    dek = models.TextField(blank=True, default='')
    # JSON {"sections": [{"heading", "text", "papers": [arxiv_id], "query"}], "closing", "papers": {id: title}, "order": [id],
    # "facts": {id: {...}}, "earlier": {id: [paper]}, "selection": {...}, "count"}
    content = models.TextField()
    papers = models.TextField(blank=True, default='')  # ',id,id,': the papers without version, to find a paper's letter
    vectors = models.BinaryField(blank=True, null=True)  # float32 embeddings of the papers, in that order
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('topic', 'lang', 'day')
        ordering = ('-day',)

    def __str__(self):
        return '%s %s (%s)' % (self.topic, self.day, self.lang)


class LetterFeedback(models.Model):
    """'Useful' (+1) or 'not useful' (-1) on a weekly letter, or on one of its papers, by a reader (see letters.py)."""
    letter = models.ForeignKey(Letter, on_delete=models.CASCADE, related_name='feedback')
    arxiv_id = models.CharField(max_length=100, blank=True, default='')  # '' for the whole letter
    value = models.SmallIntegerField()
    visitor = models.CharField(max_length=80)  # 'u<user id>', or the hashed IP address of a visitor without an account
    created = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('letter', 'arxiv_id', 'visitor')


class LetterSubscription(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='letter_subscriptions')
    topic = models.CharField(max_length=20)
    lang = models.CharField(max_length=10, default='en')
    active = models.BooleanField(default=True)
    last_letter = models.DateField(blank=True, null=True)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('user', 'topic')


class WatchedProject(models.Model):
    """A Premium user's ongoing project, compared with every new announcement to catch close papers (see scoops.py)."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='watched_projects')
    title = models.CharField(max_length=300)
    description = models.TextField(blank=True, default='')  # written by the user, or by the model from their draft
    author_name = models.CharField(max_length=1000, blank=True, default='')  # the user's and their coauthors' names, one per line: their papers are left out
    search_text = models.TextField(blank=True, default='')  # the description told as an English abstract, embedded
    lang = models.CharField(max_length=10, default='en')
    vector = models.BinaryField(blank=True, null=True)
    vector_key = models.CharField(max_length=64, blank=True, default='')
    last_day = models.DateField(blank=True, null=True)  # the last announcement compared with it; None until the first check
    # its question, method, data, expected results and the names that identify it (JSON), each facet embedded apart
    facets = models.TextField(blank=True, default='')
    facet_vectors = models.BinaryField(blank=True, null=True)
    competitors = models.TextField(blank=True, default='')  # names, one per line: their new papers are always read
    references = models.TextField(blank=True, default='')  # the arXiv ids or DOIs it builds on, one per line
    draft_text = models.TextField(blank=True, default='')  # kept only when its author asks, for the full-text comparisons
    NOTIFY = [('daily', 'Every overlap the day it is found'), ('strong', 'Strong overlaps at once, partial ones weekly')]
    notify = models.CharField(max_length=10, choices=NOTIFY, default='daily')
    weekly_sent = models.DateTimeField(blank=True, null=True)  # the last email with its partial overlaps (notify='strong')
    subfields = models.CharField(max_length=200, blank=True, default='')  # journal subfields of its prior art, followed
    prior_status = models.CharField(max_length=10, blank=True, default='')  # '', 'pending', 'done', 'failed'
    prior_checked = models.DateTimeField(blank=True, null=True)
    prior_found = models.PositiveIntegerField(default=0)  # candidates of the prior art search close enough to be judged
    prior_limited = models.BooleanField(default=False)  # OpenAlex could not be searched (daily budget or outage)
    openreview_checked = models.DateTimeField(blank=True, null=True)  # its last search of the new OpenReview submissions
    activity = models.TextField(blank=True, default='')  # JSON {"2026-10": papers above the floor that month}
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ('-created',)

    def __str__(self):
        return '%s: %s' % (self.user.username, self.title)

    def facet_data(self):
        import json
        try:
            data = json.loads(self.facets or '{}')
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def own_names(self):
        return [n.strip() for n in self.author_name.replace(';', '\n').splitlines() if n.strip()]

    def competitor_list(self):
        return [n.strip() for n in self.competitors.replace(';', '\n').splitlines() if n.strip()]

    def reference_list(self):
        return [r.strip() for r in self.references.replace(',', '\n').split() if r.strip()]


class ScoopMatch(models.Model):
    """A new paper close to a watched project, with what it shares with it and what stays the project's own."""
    project = models.ForeignKey(WatchedProject, on_delete=models.CASCADE, related_name='matches')
    arxiv_id = models.CharField(max_length=100)  # AnnouncedPaper.arxiv_id
    title = models.TextField()
    authors = models.TextField(blank=True, default='')  # JSON list of names
    announced = models.DateField()
    similarity = models.FloatField()
    overlap = models.CharField(max_length=10)  # 'high' or 'partial'
    shared = models.TextField(blank=True, default='')
    original = models.TextField(blank=True, default='')
    kind = models.CharField(max_length=10, default='new')  # 'new' (announced after it was watched) or 'prior' (published before)
    aspects = models.TextField(blank=True, default='')  # JSON {"question": "same|close|different", "method", "data", "results"}
    action = models.CharField(max_length=15, blank=True, default='')  # 'cite', 'differentiate', 'contact', 'hurry'
    signals = models.CharField(max_length=100, blank=True, default='')  # why it was read: 'similarity,entity,competitor,references'
    status = models.CharField(max_length=12, blank=True, default='')  # its reader's verdict: '', 'relevant', 'irrelevant'
    vector = models.BinaryField(blank=True, null=True)  # its embedding, for the reader's verdicts to steer later checks
    deep = models.TextField(blank=True, default='')  # JSON comparison with the paper's full text
    deep_status = models.CharField(max_length=12, blank=True, default='')  # '', 'pending', 'done', 'unavailable', 'failed'
    deep_started = models.DateTimeField(blank=True, null=True)
    emailed = models.BooleanField(default=False)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('project', 'arxiv_id')
        ordering = ('-announced', '-similarity')

    def author_list(self):
        import json
        return json.loads(self.authors or '[]')

    def aspect_data(self):
        import json
        try:
            data = json.loads(self.aspects or '{}')
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def deep_data(self):
        import json
        try:
            data = json.loads(self.deep or '{}')
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def signal_list(self):
        return [s for s in self.signals.split(',') if s]

    def is_openreview(self):
        return self.arxiv_id.startswith('openreview_')

    def link(self):
        """Its page on the site, or on OpenReview for a submission the site cannot open."""
        from django.utils.translation import get_language
        if self.is_openreview():
            return 'https://openreview.net/forum?id=%s' % self.arxiv_id[len('openreview_'):]
        return '/%s/paper/%s/' % (get_language(), self.arxiv_id)


class PaperVersion(models.Model):
    """The latest arXiv version seen of a paper someone follows or keeps (see changes.py)."""
    arxiv_id = models.CharField(max_length=100, unique=True)  # without version, arXiv form ('hep-th/9901001')
    version = models.PositiveIntegerField()
    checked = models.DateTimeField()


class VersionAlert(models.Model):
    """A new version of a paper a user follows, to email with what changed."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='version_alerts')
    arxiv_id = models.CharField(max_length=100)
    old = models.PositiveIntegerField()
    new = models.PositiveIntegerField()
    emailed = models.BooleanField(default=False)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('user', 'arxiv_id', 'new')


class PublicationAlert(models.Model):
    """A paper a user follows was published in a journal, or got a retraction or correction (see publication_alerts.py)."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='publication_alerts')
    arxiv_id = models.CharField(max_length=100)  # the paper as followed ('2101.00001', 'hep-th/9901001')
    paper = models.CharField(max_length=100, blank=True, default='')  # its page ('2101.00001v2')
    title = models.TextField(blank=True, default='')
    kind = models.CharField(max_length=30)  # 'published', or a notice: 'retraction', 'correction'...
    journal = models.CharField(max_length=300, blank=True, default='')
    doi = models.CharField(max_length=300, blank=True, default='')
    emailed = models.BooleanField(default=False)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('user', 'arxiv_id', 'kind', 'doi')


class ReferenceWatch(models.Model):
    """The references of a manuscript a Premium user watches until it is published (see refcheck_watch.py)."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='reference_watches')
    check_key = models.CharField(max_length=200)  # the bibliography check (Generated kind 'refcheck') it comes from
    name = models.CharField(max_length=200, blank=True, default='')
    refs = models.TextField(default='[]')  # JSON [{key, title, arxiv, doi, state}]; state: what the last check saw
    created = models.DateTimeField(auto_now_add=True)
    checked = models.DateTimeField(blank=True, null=True)
    until = models.DateTimeField()

    class Meta:
        unique_together = ('user', 'check_key')


class AIPrice(models.Model):
    """Price of an OpenAI model, set in the admin, to turn the counted tokens into dollars (see usage.py)."""
    model = models.CharField('modèle', max_length=100, unique=True, help_text='Identifiant exact de l’API OpenAI.')
    input_per_million = models.DecimalField('$ par million de tokens en entrée', max_digits=8, decimal_places=4, default=0)
    output_per_million = models.DecimalField('$ par million de tokens en sortie', max_digits=8, decimal_places=4, default=0,
        help_text='Pour la synthèse vocale, le prix par million de caractères va en entrée.')

    class Meta:
        verbose_name = 'prix d’un modèle IA'
        verbose_name_plural = 'prix des modèles IA'

    def __str__(self):
        return self.model


class AIUsage(models.Model):
    """Tokens used by the AI in a day, for one task, model and user (see usage.py)."""
    day = models.DateField('jour', db_index=True)
    task = models.CharField('tâche', max_length=40)
    model = models.CharField('modèle', max_length=100)
    user = models.ForeignKey(User, on_delete=models.SET_NULL, blank=True, null=True, related_name='ai_usage')
    calls = models.PositiveIntegerField('appels', default=0)
    prompt_tokens = models.PositiveBigIntegerField('tokens en entrée', default=0)
    completion_tokens = models.PositiveBigIntegerField('tokens en sortie', default=0)

    class Meta:
        verbose_name = 'usage de l’IA'
        verbose_name_plural = 'usage de l’IA'
        ordering = ('-day', 'task')
        indexes = [models.Index(fields=['day', 'task', 'model', 'user'])]

    def cost(self, prices=None):
        """Dollars, from AIPrice; None when the model has no price."""
        if prices is None:
            prices = {p.model: p for p in AIPrice.objects.all()}
        price = prices.get(self.model)
        if price is None:  # OpenAI answers with the dated snapshot: gpt-6-luna-2026-08-05 is priced as gpt-6-luna
            price = next((prices[name] for name in sorted(prices, key=len, reverse=True)
                          if self.model.startswith(name + '-')), None)
        if price is None:
            return None
        return (self.prompt_tokens * float(price.input_per_million) +
                self.completion_tokens * float(price.output_per_million)) / 1e6


class AnnouncementSent(models.Model):
    """An announcement email a user got, so a command run again does not send it twice (see announce_tools)."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='announcements')
    name = models.CharField(max_length=50)
    sent = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('user', 'name')


class SavedSearch(models.Model):
    """A user's validated search and optional opt-in watch of its new matches (see saved_searches.py)."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='saved_searches')
    name = models.CharField(max_length=120)
    params = models.JSONField(default=dict)
    fingerprint = models.CharField(max_length=64)
    lang = models.CharField(max_length=10, default='en')
    watch_enabled = models.BooleanField(default=False)
    frequency = models.CharField(max_length=10, choices=[('daily', 'Daily'), ('weekly', 'Weekly')], default='weekly')
    email = models.BooleanField(default=True)  # False: the new papers only go to the page and the RSS feed
    mute = models.BooleanField(default=False)  # new papers closer to one marked not relevant stay on the page only
    categories = models.CharField(max_length=300, blank=True, default='')  # arXiv/bioRxiv/medRxiv codes the watch keeps to
    seen = models.JSONField(default=list)
    matches = models.JSONField(default=list)  # the new papers found, newest check first (saved_searches.MAX_HISTORY)
    pending = models.JSONField(default=list)  # new papers waiting for the user's digest (digest_bundle)
    found_total = models.PositiveIntegerField(default=0)
    truncated = models.BooleanField(default=False)  # the last check could not read its whole window
    feed_key = models.CharField(max_length=32, blank=True, default='', db_index=True)
    watch_claim_until = models.DateTimeField(null=True, blank=True)
    last_attempt = models.DateTimeField(null=True, blank=True)
    last_checked = models.DateTimeField(null=True, blank=True)
    last_sent = models.DateTimeField(null=True, blank=True)
    last_viewed = models.DateTimeField(null=True, blank=True)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ('-created', '-pk')
        constraints = [models.UniqueConstraint(fields=('user', 'fingerprint'), name='unique_user_saved_search')]

    def get_absolute_url(self):
        from urllib.parse import urlencode
        from django.urls import reverse
        return reverse('search_results') + '?' + urlencode(self.params, doseq=True)


class SavedSearchFeedback(models.Model):
    """Relevant (+1) or not (-1), said of a paper a watch found: the next new papers are ranked with it."""
    saved = models.ForeignKey(SavedSearch, on_delete=models.CASCADE, related_name='feedback')
    key = models.CharField(max_length=200)
    value = models.SmallIntegerField()
    vector = models.BinaryField(blank=True, null=True)  # the paper's embedding, kept after DigestVector is cleaned up
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('saved', 'key'), name='unique_saved_search_feedback')]


class StudentLeadsShare(models.Model):
    """A read-only link to a student's saved leads and their progress, for a supervisor: never their drafts,
    their notes only when the student says so, never who they are."""
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='student_leads_share')
    token = models.CharField(max_length=32, unique=True)
    expires = models.DateTimeField()
    notes = models.BooleanField(default=False)
    created = models.DateTimeField(auto_now_add=True)


class StudentShortlist(models.Model):
    """Private, source-backed placement lead saved by its student, never an offer."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='student_shortlist')
    candidate_key = models.CharField(max_length=64)
    snapshot = models.JSONField(default=dict)
    status = models.CharField(max_length=16, default='explore', choices=[
        ('explore', 'To explore'), ('read', 'Paper read'),
        ('contacted', 'Contacted'), ('followed_up', 'Followed up'), ('replied', 'Reply received'),
        ('interview', 'Interview'), ('declined', 'Declined'), ('accepted', 'Accepted')])
    notes = models.TextField(blank=True, default='')
    draft = models.TextField(blank=True, default='')  # the email as its student edited it; '' for the one written from the lead
    remind_on = models.DateField(null=True, blank=True)
    email_reminder = models.BooleanField(default=False)  # also emailed on remind_on (students.send_reminders)
    reminded = models.DateField(null=True, blank=True)  # the remind_on date already emailed
    # New papers of the person, in any journal (OpenAlex author), emailed (students.watch_new_papers)
    watch = models.BooleanField(default=False)
    watch_checked = models.DateField(null=True, blank=True)
    watch_seen = models.TextField(blank=True, default='')  # JSON list of the OpenAlex work ids already known
    watch_new = models.TextField(blank=True, default='')  # JSON list of the latest new papers found, newest first
    revision = models.PositiveIntegerField(default=0)
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('user', 'candidate_key')
        ordering = ('-updated', '-pk')


class TopicMapWatch(models.Model):
    """A map of who works on a topic its owner follows: its searches are run again every month and the new
    papers emailed (teams.watch_maps)."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='topic_map_watches')
    row = models.ForeignKey(Generated, on_delete=models.CASCADE, related_name='watches')
    checked = models.DateField(null=True, blank=True)  # None until the first check, which only learns what exists
    seen = models.TextField(blank=True, default='')  # JSON list of the OpenAlex work ids already known, newest first
    known = models.TextField(blank=True, default='')  # JSON list of the OpenAlex author ids already on the map or told
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('user', 'row')


class PressKitReport(models.Model):
    """A mistake a reader reports in a press kit (see presskit.py): a quote, a number, an expert..."""
    arxiv_id = models.CharField(max_length=200)
    lang = models.CharField(max_length=10)
    section = models.CharField(max_length=20)
    item = models.CharField(max_length=500, blank=True, default='')  # what the report is about: a claim, a name
    text = models.TextField()
    user = models.ForeignKey(User, null=True, on_delete=models.SET_NULL)
    kit_updated = models.DateTimeField(null=True)  # the version of the kit that was read
    created = models.DateTimeField(auto_now_add=True)
    handled = models.BooleanField(default=False)

    class Meta:
        indexes = [models.Index(fields=['user', 'created'])]


class OutreachContact(models.Model):
    """One initial feedback invitation per address; silence is never an invalid-address verdict."""
    user = models.ForeignKey(User, null=True, on_delete=models.SET_NULL)
    email = models.EmailField(unique=True)
    lang = models.CharField(max_length=10, default='en')
    status = models.CharField(max_length=20, default='sending', choices=[
        ('sending', 'Envoi en cours / à vérifier'), ('sent', 'Accepté par le serveur SMTP'),
        ('dispatched', 'Transmis au serveur du destinataire'), ('delivered', 'Livré'),
        ('suppressed', 'Bloqué par CloudMailin, non envoyé'),
        ('replied', 'Réponse reçue'), ('bounced', 'Adresse rejetée définitivement'),
        ('unsubscribed', 'Désinscrit'), ('failed', 'Erreur / livraison à vérifier')])
    subject = models.CharField(max_length=200)
    body = models.TextField(blank=True)
    error = models.TextField(blank=True)
    created = models.DateTimeField(auto_now_add=True)
    sent = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ('-created',)
        verbose_name = 'contact de relance'
        verbose_name_plural = 'relances et retours'


class NeighbourFeedback(models.Model):
    """A reader marked a paper listed around another one as not relevant (neighbours.py): it leaves their list,
    and everyone's once enough readers agree."""
    arxiv_id = models.CharField(max_length=100)  # the paper whose page lists it
    ref = models.CharField(max_length=100)  # the paper marked
    user = models.ForeignKey(User, blank=True, null=True, on_delete=models.CASCADE)
    visitor = models.CharField(max_length=64, blank=True, default='')  # hashed address of a visitor without an account
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=['arxiv_id', 'ref'])]
        verbose_name = 'voisin jugé hors sujet'
        verbose_name_plural = 'voisins jugés hors sujet'

    def __str__(self):
        return '%s autour de %s' % (self.ref, self.arxiv_id)


class TdmDecision(models.Model):
    """What someone decided, after reading a site's terms, about papers whose rights tdm.py could not establish
    (review_required): read them under the TDM exception, or never read them."""
    STATUSES = [('eligible_under_exception', 'Lire sous l’exception TDM (après vérification des oppositions)'),
                ('blocked', 'Ne jamais lire')]
    domain = models.CharField('site', max_length=200, unique=True,
                              help_text='Nom de domaine des copies concernées, sous-domaines compris (hal.science, europepmc.org…).')
    status = models.CharField('décision', max_length=30, choices=STATUSES)
    note = models.TextField('justification', help_text='Conditions lues, lien, date.')
    decided_by = models.CharField('décidé par', max_length=100, blank=True)
    updated = models.DateTimeField('mise à jour', auto_now=True)

    class Meta:
        verbose_name = 'décision TDM'
        verbose_name_plural = 'décisions TDM'
        ordering = ('domain',)

    def __str__(self):
        return '%s : %s' % (self.domain, self.get_status_display())

    def save(self, *args, **kwargs):
        self.domain = self.domain.strip().lower().removeprefix('www.')
        super().save(*args, **kwargs)
        from django.core.cache import cache
        cache.delete('tdm-decisions')

    def delete(self, *args, **kwargs):
        result = super().delete(*args, **kwargs)
        from django.core.cache import cache
        cache.delete('tdm-decisions')
        return result


class TdmCount(models.Model):
    """How many summaries a day read the full text under each answer of tdm.py."""
    day = models.DateField('jour')
    status = models.CharField('statut', max_length=30)
    count = models.PositiveIntegerField('résumés', default=0)

    class Meta:
        verbose_name = 'statut TDM des résumés'
        verbose_name_plural = 'statuts TDM des résumés'
        ordering = ('-day', 'status')
        constraints = [models.UniqueConstraint(fields=['day', 'status'], name='tdm_count_day_status')]

    def __str__(self):
        return '%s %s : %d' % (self.day, self.status, self.count)


class Trash(models.Model):
    """What a user deleted at once (removal.py): kept removal.TRASH_DAYS to be restored, then purged."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='trash')
    label = models.CharField(max_length=300, blank=True, default='')  # what it was, for the list in the dashboard
    count = models.PositiveIntegerField(default=0)
    rows = models.TextField(default='[]')  # the deleted objects and what went with them, serialized (django.core.serializers)
    revive = models.JSONField(default=dict)  # rows deactivated, not deleted: {'assistant': [pk...], 'share': [pk...]}
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ('-created', '-pk')


class BlueskyPost(models.Model):
    """A post of the Bluesky accounts of the site (bluesky.py): a weekly letter ('letter', key 'topic/day'), then its
    papers one a day ('paper', key the arXiv id), each posted once per theme."""
    KINDS = [('letter', 'Lettre de la semaine'), ('paper', 'Article')]
    network = models.CharField(max_length=20, default='bluesky')
    topic = models.CharField(max_length=20)
    kind = models.CharField(max_length=10, choices=KINDS)
    key = models.CharField(max_length=100)
    account = models.CharField(max_length=200)
    uri = models.CharField(max_length=300, blank=True, default='')
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('network', 'topic', 'kind', 'key')
        ordering = ('-created',)
        verbose_name = 'post Bluesky'
        verbose_name_plural = 'posts Bluesky'

    def __str__(self):
        return '%s %s %s' % (self.topic, self.kind, self.key)


class Prospect(models.Model):
    """An email to someone who has no account, written by outreach.py and sent only once a staff member approved it
    on /admin/prospection/: the authors of the papers picked by a weekly letter (kind 'author')."""
    STATUSES = [('pending', 'À valider'), ('approved', 'Validé, en attente d’envoi'), ('sent', 'Envoyé'),
                ('rejected', 'Écarté'), ('failed', 'Échec d’envoi'), ('expired', 'Expiré'), ('no_email', 'Sans adresse')]
    kind = models.CharField(max_length=20, default='author')
    status = models.CharField(max_length=10, choices=STATUSES, default='pending', db_index=True)
    email = models.EmailField(blank=True, default='', db_index=True)
    name = models.CharField(max_length=200, blank=True, default='')
    arxiv_id = models.CharField(max_length=100, blank=True, default='', db_index=True)
    topic = models.CharField(max_length=20, blank=True, default='')
    letter_day = models.DateField(blank=True, null=True)
    subject = models.CharField(max_length=300, blank=True, default='')
    body = models.TextField(blank=True, default='')
    created = models.DateTimeField(auto_now_add=True)
    decided = models.DateTimeField(blank=True, null=True)
    sent = models.DateTimeField(blank=True, null=True)

    class Meta:
        ordering = ('-created',)
        verbose_name = 'prospect'
        verbose_name_plural = 'prospects'

    def __str__(self):
        return '%s %s (%s)' % (self.email or self.arxiv_id, self.kind, self.status)


class RemovedPaper(models.Model):
    """A paper taken off the site at its authors' request (takedown.py): every address naming it answers 410, no
    list shows it, no tool reads it, and saving it in the admin deletes what the site kept of it."""
    arxiv_id = models.CharField('identifiant arXiv', max_length=100, unique=True,
                                help_text='Sans version : 2311.18453 ou hep-th/9901001.')
    requested_by = models.CharField('demandé par', max_length=200, blank=True, default='')
    contact = models.EmailField('adresse', blank=True, default='')
    reason = models.TextField('motif', blank=True, default='')
    created = models.DateTimeField('retiré le', auto_now_add=True)
    purged = models.TextField('données supprimées', blank=True, default='', editable=False)

    class Meta:
        verbose_name = 'article retiré'
        verbose_name_plural = 'articles retirés'
        ordering = ('-created',)

    def __str__(self):
        return self.arxiv_id
