from io import StringIO
from unittest import mock

from django.contrib.auth.models import User
from django.core.cache import cache
from django.core.management import call_command
from django.test import TestCase

from . import takedown
from .models import ArxivPaper, Generated, PaperText, PaperVisit, SummaryPaper


@mock.patch.object(takedown, 'REMOVED', {'2311.18453', 'hep-th/9901001'})
class TakedownTests(TestCase):
    def setUp(self):
        cache.clear()

    def test_ids_with_and_without_version(self):
        for aid in ('2311.18453', '2311.18453v1', '2311.18453v12', 'hep-th--9901001v2', 'hep-th/9901001'):
            self.assertTrue(takedown.removed(aid), aid)
        for aid in ('2311.18454v1', '2311.184530v1', '12311.18453', ''):
            self.assertFalse(takedown.removed(aid), aid)

    def test_every_address_naming_it_is_gone(self):
        for path in ('/en/paper/2311.18453v1/', '/fr/paper/2311.18453/', '/paper/2311.18453v2/',
                     '/og/en/p/2311.18453v1.png', '/abs/2311.18453', '/en/paper/hep-th--9901001v1/'):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 410, path)
            self.assertEqual(response['X-Robots-Tag'], 'noindex')

    def test_other_papers_are_untouched(self):
        self.assertFalse(takedown.names_removed('/en/paper/2311.18454v1/'))
        self.assertFalse(takedown.names_removed('/en/paper/2311.184531v1/'))

    def test_headless_summary_refuses_it(self):
        from . import consumers
        with mock.patch.object(consumers, 'HeadlessSummary') as headless:
            consumers.summarize_now('2311.18453v1', 'en')
        headless.assert_not_called()

    def test_command_counts_then_deletes_and_keeps_the_readers_history(self):
        paper = ArxivPaper.objects.create(arxiv_id='2311.18453v1', title='T', abstract='A')
        other = ArxivPaper.objects.create(arxiv_id='2311.18454v1', title='U', abstract='B')
        SummaryPaper.objects.create(paper=paper, lang='en', summary='S')
        PaperText.objects.create(arxiv_id='2311.18453v1', text='x', source='pdf')
        user = User.objects.create_user('reader', 'r@example.com', 'pw')
        visit = PaperVisit.objects.create(user=user, arxiv_id='2311.18453v1', paper=paper)
        Generated.objects.create(kind='neighbours', key='2311.18453v1', status='done', content='{}')
        mine = Generated.objects.create(kind='refcheck', key='2311.18453v1', status='done', content='{}', user=user)
        out = StringIO()
        call_command('takedown', stdout=out)
        self.assertIn('ArxivPaper: 1', out.getvalue())
        self.assertTrue(ArxivPaper.objects.filter(pk=paper.pk).exists())
        call_command('takedown', '--delete', stdout=StringIO())
        self.assertFalse(ArxivPaper.objects.filter(pk=paper.pk).exists())
        self.assertFalse(SummaryPaper.objects.exists())
        self.assertFalse(PaperText.objects.exists())
        self.assertTrue(ArxivPaper.objects.filter(pk=other.pk).exists())
        self.assertEqual(list(Generated.objects.values_list('pk', flat=True)), [mine.pk])
        visit.refresh_from_db()
        self.assertIsNone(visit.paper_id)
