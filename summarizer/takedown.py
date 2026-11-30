"""Papers taken off the site at their authors' request (RemovedPaper rows, added in the admin).

A removed paper is answered 410 Gone at every address that names it (the paper page in every language, its preview
image, chat, audio, exports, the /abs/ redirect: Middleware); the lists that show other papers leave it out
(neighbours, search, digests, letters...: keep()); the tools refuse it (readable()); the summary pipeline refuses it
(the page's websocket, the digest's summarize_now). Saving it in the admin deletes what the site kept of it
(purge(); also `manage.py takedown`). Users' own rows (their reading history, collections, chats, their own results)
stay theirs; the links in them lead to the 410.

The ids are read from the database at most every TTL seconds by each process, and at once in the process that
saves or deletes one.
"""
import logging
import re
import time

from django.db.models.signals import post_delete, post_save
from django.utils import timezone
from django.dispatch import receiver
from django.shortcuts import render

TTL = 30

logger = logging.getLogger(__name__)

_ID = re.compile(r'(?<![\w.])(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?(?:/|--)\d{7})(?:v\d+)?(?!\w|\.\d)')
_cache = {'ids': None, 'at': 0.0}


def base(arxiv_id):
    """The arXiv id without version, in arXiv form ('hep-th--9901001v2' -> 'hep-th/9901001'; 'arXiv:2311.18453v1',
    'arxiv_2311.18453v1' -> '2311.18453')."""
    aid = re.sub(r'^(?:arxiv[:_])', '', (arxiv_id or '').strip(), flags=re.I)
    return re.sub(r'v\d+$', '', aid).replace('--', '/')


def ids():
    """The removed ids (without version)."""
    now = time.monotonic()
    if _cache['ids'] is None or now - _cache['at'] > TTL:
        from .models import RemovedPaper
        try:
            _cache['ids'] = frozenset(RemovedPaper.objects.values_list('arxiv_id', flat=True))
        except Exception:  # the table is not there yet (migrating), or the database does not answer
            logger.exception('Removed papers not read: the last known list is used')
            return _cache['ids'] or frozenset()
        _cache['at'] = now
    return _cache['ids']


def forget():
    _cache['ids'] = None


def removed(arxiv_id):
    return bool(arxiv_id) and base(str(arxiv_id)) in ids()


def removed_now(arxiv_id):
    """removed(), read from the database itself: where a paper could be summarized or stored again, so that no
    process still on its TTL-old list writes back what the admin has just deleted."""
    from .models import RemovedPaper
    return bool(arxiv_id) and RemovedPaper.objects.filter(arxiv_id=base(str(arxiv_id))).exists()


def contacts():
    """The addresses of the people who asked for a removal: never prospected."""
    from .models import RemovedPaper
    return {e.strip().lower() for e in RemovedPaper.objects.exclude(contact='').values_list('contact', flat=True)}


def names_removed(text):
    """Whether a path or text names a removed paper."""
    found = [m.group(0) for m in _ID.finditer(text or '')]
    return bool(found) and any(base(f) in ids() for f in found)


def keep(items, key='arxiv_id'):
    """The items of a list that do not name a removed paper; key is a dict key, an attribute or a function."""
    if not ids():
        return items
    get = key if callable(key) else (lambda i: i.get(key) if isinstance(i, dict) else getattr(i, key, None))
    kept = [i for i in items if not removed(get(i))]
    if hasattr(items, 'has_more'):  # sources.SearchRows
        return type(items)(kept, has_more=items.has_more)
    return kept


_ENTRY = re.compile(rb'<entry\b.*?</entry>\s*', re.S)
_ENTRY_ID = re.compile(rb'<id>([^<]*)</id>')


def strip_atom(body):
    """An Atom feed (bytes) without the entries of removed papers."""
    if not ids():
        return body

    def drop(m):
        found = _ENTRY_ID.search(m.group(0))
        return b'' if found and names_removed(found.group(1).decode('utf-8', 'replace')) else m.group(0)
    return _ENTRY.sub(drop, body)


def gone(request):
    response = render(request, 'summarizer/removed.html', status=410)
    response['X-Robots-Tag'] = 'noindex'
    response['Cache-Control'] = 'no-store'
    return response


class Middleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if names_removed(request.path):
            return gone(request)
        return self.get_response(request)


@receiver(post_save, sender='summarizer.RemovedPaper')
@receiver(post_delete, sender='summarizer.RemovedPaper')
def _changed(**kwargs):
    forget()


# Every model that names a paper by an arxiv_id field or a key to ArxivPaper is in one of these (test_takedown
# checks it): deleted by purge (by its arxiv_id, or with the ArxivPaper row), or kept, and why.
DELETED = ('PickledData', 'PaperText', 'PaperEmbedding', 'DigestVector', 'AnnouncedPaper', 'CitationCache',
           'PaperAudio', 'PaperVersion', 'DigestItem')
KEPT = {
    'PaperVisit': 'the reader\'s history: unlinked from the paper row',
    'Prospect': 'author emails: those not sent yet are rejected',
    'PaperHistory': 'log of the summary runs (quotas)',
    'PDFHistory': 'log of the PDF downloads (quotas)',
    'AIassistant': 'a member\'s conversations',
    'DigestDelivery': 'log of the digests already sent',
    'DigestFeedback': 'a member\'s feedback on a digest',
    'DigestClick': 'log of the clicks in digests',
    'CollectionPaper': 'a member\'s collection',
    'FollowedPaper': 'a member\'s citation alert',
    'LetterFeedback': 'a reader\'s feedback on a letter',
    'ScoopMatch': 'a member\'s scoop watch',
    'VersionAlert': 'a member\'s version alert',
    'PublicationAlert': 'a member\'s publication alert',
    'PressKitReport': 'a reader\'s report of a mistake',
    'NeighbourFeedback': 'a reader\'s mark on a neighbour',
}


def purge(arxiv_ids, delete=True):
    """Delete what the site keeps of these papers for everyone: the paper (its summaries, authors, votes and
    neighbours go with it), its text, index, vectors, audio, citations, listings, the shared results keyed by it.
    [(what, count)], and the generated pages or letters that still name it, to be read by hand. delete=False
    only counts."""
    from django.db import transaction
    from django.db.models import Q
    from .models import ArxivPaper, BlueskyPost, Generated, Letter, PaperVisit, Prospect, TrendPaper

    arxiv_ids = sorted({base(a) for a in arxiv_ids if a})

    def rows(model, field, qs=None):
        qs = model.objects.all() if qs is None else qs
        pks = []
        for aid in arxiv_ids:
            for pk, value in qs.filter(**{field + '__startswith': aid}).values_list('pk', field):
                if base(value) == aid:
                    pks.append(pk)
        return model.objects.filter(pk__in=pks)

    found = [(ArxivPaper, rows(ArxivPaper, 'arxiv_id'))]
    from django.apps import apps
    found += [(m, rows(m, 'arxiv_id')) for m in (apps.get_model('summarizer', name) for name in DELETED)]
    found.append((TrendPaper, rows(TrendPaper, 'key')))
    # the shared results keyed by the paper (neighbours, press kit status...), never a user's own
    found.append((Generated, rows(Generated, 'key', Generated.objects.filter(user=None))))
    mentions = []
    for aid in arxiv_ids:
        mentions += ['Generated %d %s %s' % (pk, kind, key) for pk, kind, key in
                     Generated.objects.filter(content__contains=aid).exclude(pk__in=found[-1][1])
                     .values_list('pk', 'kind', 'key')]
        mentions += ['post %s %s %s' % (network, topic, uri or '(no uri)') for network, topic, uri in
                     BlueskyPost.objects.filter(kind='paper', key__startswith=aid).values_list('network', 'topic', 'uri')]
        mentions += ['Letter %d' % pk for pk in Letter.objects.filter(
            Q(content__contains=aid) | Q(papers__contains=',%s,' % aid)).values_list('pk', flat=True)]
    # the author emails written about the paper and not sent yet
    queued = rows(Prospect, 'arxiv_id', Prospect.objects.filter(status__in=('pending', 'approved')))
    if not delete:
        return [(m.__name__, qs.count()) for m, qs in found] + [('Prospect', queued.count())], mentions
    counts = []
    with transaction.atomic():
        # the reading history stays the reader's, without the paper row
        PaperVisit.objects.filter(paper__in=found[0][1]).update(paper=None)
        for model, qs in found:
            counts.append((model.__name__, qs.delete()[0]))
        counts.append(('Prospect', queued.update(status='rejected', decided=timezone.now())))
    return counts, mentions
