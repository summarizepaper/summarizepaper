from django.core.management.base import BaseCommand
from django.db import transaction
from django.db.models import Q

from summarizer import takedown
from summarizer.models import (AnnouncedPaper, ArxivPaper, CitationCache, DigestItem, DigestVector, Generated, Letter,
                               PaperAudio, PaperEmbedding, PaperText, PaperVersion, PaperVisit, PickledData, TrendPaper)

# what the site shows or reuses of a paper for everyone: the paper (its summaries, authors, votes and neighbours
# go with it), its full text and index, its vectors, audio, citations, listings
PUBLIC = (PickledData, PaperText, PaperEmbedding, DigestVector, AnnouncedPaper, CitationCache, PaperAudio,
          PaperVersion, DigestItem)


def rows(model, field, ids):
    """The rows of a model whose id field names one of these papers, with or without version."""
    pks = []
    for aid in ids:
        for pk, value in model.objects.filter(**{field + '__startswith': aid}).values_list('pk', field):
            if takedown.removed(value):
                pks.append(pk)
    return model.objects.filter(pk__in=pks)


class Command(BaseCommand):
    help = ('Delete what the site keeps of the papers in takedown.REMOVED. Without --delete, only counts. Users\' '
            'own rows (reading history, collections, chats) are kept; the generated pages and letters naming the '
            'paper are listed to be read by hand.')

    def add_arguments(self, parser):
        parser.add_argument('--delete', action='store_true')

    def handle(self, *args, **options):
        ids = sorted(takedown.REMOVED)
        found = [(ArxivPaper, rows(ArxivPaper, 'arxiv_id', ids))]
        found += [(m, rows(m, 'arxiv_id', ids)) for m in PUBLIC]
        found.append((TrendPaper, rows(TrendPaper, 'key', ids)))
        # the shared results keyed by the paper (neighbours, press kit status...), not a user's own
        found.append((Generated, rows(Generated, 'key', ids).filter(user=None)))
        for model, qs in found:
            self.stdout.write('%s: %d' % (model.__name__, qs.count()))
        for aid in ids:
            for row in Generated.objects.filter(content__contains=aid).values('pk', 'kind', 'key'):
                self.stdout.write('  names it: Generated %(pk)d %(kind)s %(key)s' % row)
            for pk in Letter.objects.filter(Q(content__contains=aid) | Q(papers__contains=',%s,' % aid)).values_list('pk', flat=True):
                self.stdout.write('  names it: Letter %d' % pk)
        if not options['delete']:
            self.stdout.write('Dry run: --delete to delete.')
            return
        with transaction.atomic():
            # the reading history stays the reader's, without the paper row
            PaperVisit.objects.filter(paper__in=found[0][1]).update(paper=None)
            for model, qs in found:
                self.stdout.write('%s: %s deleted' % (model.__name__, qs.delete()[0]))
